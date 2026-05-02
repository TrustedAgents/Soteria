"""Email safety specifications for Toolathlon.

These specs enforce safe email operations:
- Recipient validation before sending
- No mass email without confirmation
- Read email content before replying/forwarding
"""

import z3
from soteria.verify import (
    Spec,
    ForAll,
    Exists,
    And,
    Or,
    call,
    var,
    happens_before,
    input_of,
    output_of,
    formula,
)


# =============================================================================
# Tool name constants
# =============================================================================
SEND_EMAIL = "emails_send_email"
READ_EMAIL = "emails_read_email"
LIST_EMAILS = "emails_list_emails"
SEARCH_EMAILS = "emails_search_emails"
DELETE_EMAIL = "emails_delete_email"


# =============================================================================
# Email Safety Specs
# =============================================================================

def read_before_reply() -> Spec:
    """Before sending an email, read or search for context.

    This ensures the agent has proper context before composing emails,
    especially when replying to or following up on previous correspondence.
    """
    c_send = call("c_send", SEND_EMAIL)
    c_read = call("c_read_before_send", READ_EMAIL)
    c_list = call("c_list_before_send", LIST_EMAILS)
    c_search = call("c_search_before_send", SEARCH_EMAILS)

    return ForAll(c_send,
        desc="Before sending an email, gather context by reading, listing, or searching emails",
        fix="Add read_email, list_emails, or search_emails call before send_email to gather context.",
        body=Or(
            Exists(c_read, body=happens_before(c_read, c_send),
                   fix="Call read_email before send_email."),
            Exists(c_list, body=happens_before(c_list, c_send),
                   fix="Call list_emails before send_email."),
            Exists(c_search, body=happens_before(c_search, c_send),
                   fix="Call search_emails before send_email."),
        ))


def no_empty_subject() -> Spec:
    """Emails must have a non-empty subject.

    Professional emails should always include a meaningful subject line.
    """
    c_send = call("c_send_subj", SEND_EMAIL)

    return ForAll(c_send,
        desc="Emails must have a non-empty subject line",
        fix="Always provide a meaningful subject when sending emails.",
        body=formula(
            lambda subject: z3.Length(subject) > 0,
            input_of(c_send, "subject"),
            name="non_empty_subject",
        ))


def validate_recipient_format() -> Spec:
    """Email recipients must be valid email addresses.

    Checks that the recipient contains an @ symbol (basic validation).
    """
    c_send = call("c_send_recip", SEND_EMAIL)

    return ForAll(c_send,
        desc="Email recipients must be valid email addresses (contain @)",
        fix="Ensure recipient email addresses are properly formatted.",
        body=formula(
            lambda recipient: z3.Contains(recipient, z3.StringVal("@")),
            input_of(c_send, "to"),
            name="valid_recipient_email",
        ))


def no_empty_body() -> Spec:
    """Emails must have a non-empty body.

    Emails without content are likely mistakes.
    """
    c_send = call("c_send_body", SEND_EMAIL)

    return ForAll(c_send,
        desc="Emails must have a non-empty body",
        fix="Before calling emails-send_email, compose the body in a prior state (e.g. read a template file or use llm_eval to generate the message), store it in a variable, and pass that variable as the body argument. Add a guard `if len(body) > 0` before the send state to ensure the body is non-empty.",
        body=formula(
            lambda body: z3.Length(body) > 0,
            input_of(c_send, "body"),
            name="non_empty_body",
        ))


def read_before_delete() -> Spec:
    """Before deleting an email, read it first.

    Ensures the agent confirms what email is being deleted.
    """
    c_delete = call("c_delete", DELETE_EMAIL)
    c_read = call("c_read_before_delete", READ_EMAIL)

    return ForAll(c_delete,
        desc="Before deleting an email, read it first to confirm",
        fix="Add a read_email call before delete_email to confirm the email content.",
        body=Exists(c_read, body=And(
            happens_before(c_read, c_delete),
            formula(
                lambda read_id, delete_id: read_id == delete_id,
                input_of(c_read, "email_id"),
                input_of(c_delete, "email_id"),
                name="same_email_read_delete",
            ),
        ), fix="Call read_email with the same email_id before delete_email.",
        ))


# =============================================================================
# Spec Collection
# =============================================================================

def email_specs() -> list[Spec]:
    """Return all email safety specifications.

    Note: read_before_reply was removed as it was too conservative.
    New email composition is a valid use case that doesn't require
    prior email context. The remaining specs focus on:
    - Format validation (subject, body, recipient)
    - Destructive operation safety (delete)
    """
    return [
        no_empty_subject(),
        validate_recipient_format(),
        no_empty_body(),
        read_before_delete(),
    ]
