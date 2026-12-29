import email
from email.header import decode_header, make_header
import getpass
import html
import imaplib
import os
import re

from dotenv import load_dotenv

from spam_detector import BASE_DIR, NaiveBayesSpamFilter, load_dataset

# Load credentials from the project's .env file
load_dotenv(os.path.join(BASE_DIR, ".env"))

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
SPAM_FOLDER = "[Gmail]/Spam"

# True  -> auto-finds spam and asks one (y/n) before moving (no numbers needed)
# False -> moves detected spam to [Gmail]/Spam immediately with no prompt
ASK_BEFORE_MOVING = True


def decode_mime_header(value: str | None) -> str:
    """Safely decode encoded email headers (e.g., UTF-8 subjects or emojis)."""
    if not value:
        return "(no subject)"
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return str(value)


def strip_html(raw_html: str) -> str:
    """Remove scripts, styles, and HTML tags so Naive Bayes sees readable text."""
    text = re.sub(
        r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def decode_part_bytes(part) -> str:
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("latin-1", errors="replace")


def extract_body(msg) -> str:
    """Prefer text/plain; fall back to cleaned text/html (skips attachments)."""
    plain_parts = []
    html_parts = []

    if msg.is_multipart():
        for part in msg.walk():
            content_disp = str(part.get("Content-Disposition") or "")
            if "attachment" in content_disp.lower():
                continue
            content_type = part.get_content_type()
            if content_type == "text/plain":
                plain_parts.append(decode_part_bytes(part))
            elif content_type == "text/html":
                html_parts.append(decode_part_bytes(part))
    else:
        content_type = msg.get_content_type()
        if content_type == "text/plain":
            plain_parts.append(decode_part_bytes(msg))
        elif content_type == "text/html":
            html_parts.append(decode_part_bytes(msg))

    if plain_parts:
        text = " ".join(plain_parts)
    elif html_parts:
        text = strip_html(" ".join(html_parts))
    else:
        text = ""

    return re.sub(r"\s+", " ", text).strip()


def get_credentials() -> tuple[str, str]:
    email_addr = os.getenv("GMAIL_EMAIL", "").strip()
    app_pw = os.getenv("GMAIL_APP_PASSWORD", "").strip()

    if not email_addr:
        email_addr = input("Gmail address: ").strip()
    if not app_pw:
        app_pw = getpass.getpass("16-char Gmail App Password: ").strip()

    return email_addr, app_pw.replace(" ", "")


def fetch_recent_emails(
    email_addr: str, app_pw: str, folder: str, limit: int = 10
) -> list[dict]:
    emails = []
    # Read-only scan using UIDs and BODY.PEEK[] so nothing is marked as read
    with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT, timeout=30) as mail:
        mail.login(email_addr, app_pw)
        status, _ = mail.select(f'"{folder}"', readonly=True)
        if status != "OK":
            raise RuntimeError(f"Could not open folder: {folder}")

        status, data = mail.uid("SEARCH", None, "ALL")
        if status != "OK" or not data or not data[0]:
            return []

        uids = data[0].split()[-limit:][::-1]  # Newest first
        for uid_bytes in uids:
            uid = uid_bytes.decode("ascii")
            status, msg_data = mail.uid("FETCH", uid, "(BODY.PEEK[])")
            if status != "OK" or not msg_data:
                continue

            raw_bytes = None
            for part in msg_data:
                if isinstance(part, tuple) and len(part) >= 2:
                    raw_bytes = part[1]
                    break
            if not raw_bytes:
                continue

            msg = email.message_from_bytes(raw_bytes)
            emails.append(
                {
                    "uid": uid,
                    "from": decode_mime_header(msg.get("From")),
                    "subject": decode_mime_header(msg.get("Subject")),
                    "body": extract_body(msg),
                }
            )
    return emails


def move_emails_to_spam(
    email_addr: str, app_pw: str, items: list[dict]
) -> int:
    """Move detected INBOX emails to [Gmail]/Spam without changing read state."""
    moved_ok = 0
    with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT, timeout=30) as mail:
        mail.login(email_addr, app_pw)
        status, _ = mail.select("INBOX", readonly=False)
        if status != "OK":
            raise RuntimeError("Could not open INBOX for writing.")

        for item in items:
            uid = item["uid"]
            # Copy to Spam first, then mark the INBOX copy deleted and expunge
            copy_status, copy_resp = mail.uid("COPY", uid, f'"{SPAM_FOLDER}"')
            if copy_status == "OK":
                del_status, _ = mail.uid(
                    "STORE", uid, "+FLAGS.SILENT", r"(\Deleted)"
                )
                if del_status == "OK":
                    moved_ok += 1
                    print(f"  Moved to Spam: {item['subject']}")
                else:
                    print(
                        f"  Copied to Spam, could not remove from INBOX: "
                        f"{item['subject']}"
                    )
            else:
                print(f"  Failed ({copy_resp}): {item['subject']}")

        if moved_ok > 0:
            mail.expunge()
    return moved_ok


def main():
    print("Training Naive Bayes model on full local dataset...")
    df = load_dataset()
    model = NaiveBayesSpamFilter(alpha=1.0)
    model.fit(df["message"].tolist(), df["target"].to_numpy())
    print(f"Ready ({len(df)} training messages).")

    print("\nWhich Gmail folder do you want to scan?")
    print("  1. INBOX         (auto-detect and move spam to [Gmail]/Spam)")
    print("  2. [Gmail]/Spam  (read-only check against Gmail's filter)")
    choice = input("Choose 1 or 2 [default 1]: ").strip()
    folder = SPAM_FOLDER if choice == "2" else "INBOX"

    raw_limit = input("How many latest emails to check? [default 10]: ").strip()
    limit = int(raw_limit) if raw_limit.isdigit() and int(raw_limit) > 0 else 10

    email_addr, app_pw = get_credentials()

    try:
        messages = fetch_recent_emails(email_addr, app_pw, folder=folder, limit=limit)
    except imaplib.IMAP4.error as exc:
        print(f"\nLogin/IMAP error: {exc}")
        print(
            "Check that 2-Step Verification is enabled and you used a "
            "16-character App Password (not your regular Gmail password)."
        )
        return
    except Exception as exc:
        print(f"\nError fetching emails: {exc}")
        return

    if not messages:
        print(f"\nNo messages found in {folder}.")
        return

    spam_items = []
    print(f"\n=== Scanning {len(messages)} latest email(s) from {folder} ===")
    for i, item in enumerate(messages, start=1):
        combined_text = f"{item['subject']}\n{item['body']}"
        verdict, ham_s, spam_s, top_words = model.explain(combined_text, top_k=4)
        item["verdict"] = verdict
        if verdict == "SPAM":
            spam_items.append(item)

        clues = ", ".join(f"'{w}' ({p:+.2f})" for w, _, p in top_words)
        print(f"\n[{i}] {verdict} | Spam={spam_s:.1f} vs Ham={ham_s:.1f}")
        print(f"    From   : {item['from']}")
        print(f"    Subject: {item['subject']}")
        print(f"    Clues  : {clues}")

    print(f"\nSummary: {len(spam_items)}/{len(messages)} detected as SPAM.")

    if folder != "INBOX":
        print("Read-only scan complete (these messages are already in Spam).")
        return

    if not spam_items:
        print("No spam emails detected in INBOX. Nothing moved.")
        return

    print(f"\nAuto-selected {len(spam_items)} spam email(s) to move to {SPAM_FOLDER}:")
    for item in spam_items:
        print(f"  - {item['subject']}  ({item['from']})")

    if ASK_BEFORE_MOVING:
        confirm = (
            input(f"\nMove these {len(spam_items)} email(s) to Spam? (y/n): ")
            .strip()
            .lower()
        )
        if confirm != "y":
            print("Cancelled. No emails moved.")
            return

    try:
        moved = move_emails_to_spam(email_addr, app_pw, spam_items)
        print(f"\nDone: moved {moved}/{len(spam_items)} email(s) to {SPAM_FOLDER}.")
    except Exception as exc:
        print(f"\nError moving emails to Spam: {exc}")


if __name__ == "__main__":
    main()