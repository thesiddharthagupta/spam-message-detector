import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

URL_PATTERN = re.compile(
    r"""(?ix)
    \b(?:https?://|www\.)[^\s<>"']+
    |
    \b(?:[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\.)+[a-z]{2,}
    (?:/[^\s<>"']*)?
    """
)

SHORTENER_HOSTS = {
    "bit.ly",
    "cutt.ly",
    "is.gd",
    "lnkd.in",
    "ow.ly",
    "rebrand.ly",
    "t.co",
    "tinyurl.com",
}
RESERVED_SUFFIXES = {"example", "invalid", "localhost", "local", "test"}
HOST_LABEL_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

SPAM_EXAMPLES = [
    "Congratulations you have won a free prize claim your reward now",
    "Urgent your account is suspended verify your password immediately",
    "You are selected to receive cash click here to claim your money",
    "Limited time offer buy now and get a free gift",
    "Your package delivery failed pay a fee to release it",
    "Final notice unpaid invoice pay now to avoid account closure",
    "Earn money from home guaranteed income sign up today",
    "Your bank account is locked confirm your details now",
    "Winner claim your lottery prize before it expires",
    "Act now exclusive deal click the link to get rich",
    "We detected suspicious activity verify your account immediately",
    "Free voucher waiting for you redeem it today",
    "Investment opportunity guaranteed returns send money now",
    "You have been chosen for a special reward",
    "Update your payment details to prevent service interruption",
    "Claim your bonus now this offer expires today",
    "Get a loan instantly no credit check apply now",
    "Your subscription will be cancelled click to renew payment",
    "Win a brand new phone enter your details",
    "Urgent action required confirm your identity",
]

LEGITIMATE_EXAMPLES = [
    "Hi are we still meeting for lunch tomorrow",
    "The team meeting starts at ten please bring the report",
    "Thanks for your help with the project",
    "I will call you when I arrive at the station",
    "Can you send me the notes from class",
    "Your appointment is confirmed for Tuesday at two",
    "The requested document is attached for review",
    "Dinner is ready let me know when you get home",
    "Please review the updated schedule when you have time",
    "Happy birthday hope you have a wonderful day",
    "I have received your message and will reply soon",
    "The office will be closed on Monday for the holiday",
    "Could you pick up some milk on your way home",
    "The project is on track for the agreed deadline",
    "Here is the link to the public meeting agenda",
    "Your order has shipped and should arrive on Friday",
    "Let us reschedule our call for next week",
    "The class notes are available on the school website",
    "Thanks for confirming your attendance",
    "Please let me know if you have any questions",
]


@dataclass(frozen=True)
class LinkCheck:
    url: str
    domain: str
    status: str
    risk_score: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class MessageCheck:
    spam_probability: float
    links: tuple[LinkCheck, ...]

    @property
    def invalid_links(self) -> tuple[LinkCheck, ...]:
        return tuple(link for link in self.links if link.status == "invalid")

    @property
    def suspicious_links(self) -> tuple[LinkCheck, ...]:
        return tuple(link for link in self.links if link.status == "suspicious")


def build_spam_model() -> Pipeline:
    """Train a small, local text model from the bundled illustrative examples."""
    messages = SPAM_EXAMPLES + LEGITIMATE_EXAMPLES
    labels = [1] * len(SPAM_EXAMPLES) + [0] * len(LEGITIMATE_EXAMPLES)
    model = Pipeline(
        [
            ("text", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    model.fit(messages, labels)
    return model


def extract_urls(message: str) -> tuple[str, ...]:
    """Extract web links while trimming punctuation commonly attached in prose."""
    urls: list[str] = []
    for match in URL_PATTERN.finditer(message):
        if match.start() > 0 and message[match.start() - 1] == "@":
            continue
        url = match.group(0).rstrip(".,!?;:")
        if url and url not in urls:
            urls.append(url)
    return tuple(urls)


def check_link(url: str) -> LinkCheck:
    """Assess URL syntax and common risk signals without making a network request."""
    normalized = url if "://" in url else f"https://{url}"
    reasons: list[str] = []
    risk_score = 0

    try:
        parsed = urlsplit(normalized)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        host = None
        port = None

    if not host:
        return LinkCheck(
            url=url,
            domain="",
            status="invalid",
            risk_score=100,
            reasons=("The link has no valid hostname.",),
        )

    try:
        domain = host.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError:
        domain = host.lower()
        reasons.append("The hostname could not be normalized.")
        return LinkCheck(url, domain, "invalid", 100, tuple(reasons))

    invalid_reason = _invalid_host_reason(domain)
    if invalid_reason:
        return LinkCheck(url, domain, "invalid", 100, (invalid_reason,))

    if "@" in parsed.netloc:
        risk_score += 50
        reasons.append("The URL contains user information before the hostname.")
    if parsed.scheme != "https":
        risk_score += 25
        reasons.append("The link does not use encrypted HTTPS.")
    if domain in SHORTENER_HOSTS:
        risk_score += 35
        reasons.append("The shortened link hides its final destination.")
    if "xn--" in domain:
        risk_score += 35
        reasons.append("The hostname uses an internationalized (punycode) label.")
    if port not in (None, 80, 443):
        risk_score += 15
        reasons.append("The link uses a non-standard web port.")

    status = "suspicious" if risk_score >= 25 else "format_valid"
    return LinkCheck(url, domain, status, min(risk_score, 100), tuple(reasons))


def analyze_message(message: str, model: Pipeline) -> MessageCheck:
    probability = float(model.predict_proba([message])[0][1])
    links = tuple(check_link(url) for url in extract_urls(message))
    return MessageCheck(spam_probability=probability, links=links)


def _invalid_host_reason(domain: str) -> str | None:
    try:
        address = ipaddress.ip_address(domain)
    except ValueError:
        address = None

    if address is not None:
        if not address.is_global:
            return "The link points to a private or reserved IP address."
        return None

    if domain in RESERVED_SUFFIXES or any(
        domain.endswith(f".{suffix}") for suffix in RESERVED_SUFFIXES
    ):
        return "The hostname uses a reserved or local-only domain."

    labels = domain.split(".")
    if len(labels) < 2:
        return "The hostname is incomplete and has no public domain suffix."
    if any(not HOST_LABEL_PATTERN.fullmatch(label) for label in labels):
        return "The hostname contains an invalid domain label."
    if len(labels[-1]) < 2 or not labels[-1].isalpha():
        return "The hostname has an invalid domain suffix."
    return None
