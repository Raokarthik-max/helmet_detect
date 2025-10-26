import os
import time
import threading
import smtplib
from typing import List, Optional

from email.message import EmailMessage


class EmailAlerter:
    """
    Thread-safe SMTP email alerter with cooldown and optional image attachment.
    """

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_pass: str,
        from_addr: str,
        to_addrs: List[str],
        subject_prefix: str = "PPE Alert",
        cooldown_sec: int = 60,
        attach_snapshot: bool = True,
        use_starttls: bool = True,
        timeout_sec: int = 10,
    ):
        self.smtp_host = smtp_host
        self.smtp_port = int(smtp_port)
        self.smtp_user = smtp_user
        self.smtp_pass = smtp_pass
        self.from_addr = from_addr
        self.to_addrs = [a.strip() for a in to_addrs if a.strip()]
        self.subject_prefix = subject_prefix
        self.cooldown_sec = int(cooldown_sec)
        self.attach_snapshot = attach_snapshot
        self.use_starttls = use_starttls
        self.timeout_sec = timeout_sec

        self._lock = threading.Lock()
        self._last_sent_ts: float = 0.0

    def _cooldown_ok(self) -> bool:
        now = time.time()
        return (now - self._last_sent_ts) >= self.cooldown_sec

    def _mark_sent(self):
        self._last_sent_ts = time.time()

    def send_alert(
        self,
        subject_suffix: str,
        body_text: str,
        snapshot_jpeg_bytes: Optional[bytes] = None,
    ) -> bool:
        """
        Sends an email if cooldown allows. Returns True if sent, False otherwise.
        """
        with self._lock:
            if not self._cooldown_ok():
                return False

            if not (self.smtp_host and self.smtp_port and self.from_addr and self.to_addrs):
                return False

            msg = EmailMessage()
            subject = f"{self.subject_prefix} - {subject_suffix}" if subject_suffix else self.subject_prefix
            msg["Subject"] = subject
            msg["From"] = self.from_addr
            msg["To"] = ", ".join(self.to_addrs)

            msg.set_content(body_text)

            if self.attach_snapshot and snapshot_jpeg_bytes:
                # Attach snapshot.jpg
                msg.add_attachment(
                    snapshot_jpeg_bytes,
                    maintype="image",
                    subtype="jpeg",
                    filename="snapshot.jpg",
                )

            try:
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=self.timeout_sec) as server:
                    if self.use_starttls:
                        server.starttls()
                    if self.smtp_user:
                        server.login(self.smtp_user, self.smtp_pass)
                    server.send_message(msg)
                self._mark_sent()
                return True
            except Exception:
                # Swallow to avoid crashing the main loop; you can add logging if needed.
                return False


class NoHelmetAlertLogic:
    """
    Triggers one alert after 'min_consec' consecutive frames contain any 'no helmet' detections.
    Resets when a frame has zero 'no helmet' detections.
    """
    def __init__(self, min_consec: int = 5):
        self.min_consec = max(1, int(min_consec))
        self._consec = 0
        self._alerted_in_run = False

    def update(self, has_no_helmet: bool) -> bool:
        if has_no_helmet:
            self._consec += 1
        else:
            self._consec = 0
            self._alerted_in_run = False

        if has_no_helmet and self._consec >= self.min_consec and not self._alerted_in_run:
            self._alerted_in_run = True
            return True
        return False