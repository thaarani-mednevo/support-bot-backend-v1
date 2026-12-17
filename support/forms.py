import re

from django import forms
from django.core.validators import validate_email

from .models import SupportTicket


class TicketForm(forms.ModelForm):
    class Meta:
        model = SupportTicket
        fields = ["name", "contact", "issue", "category", "portal_user_id"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["category"].required = True  # purpose is asked once, so it must be filled

    def clean_portal_user_id(self):
        value = self.cleaned_data.get("portal_user_id", "").strip()
        if value and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise forms.ValidationError("Invalid user id.")
        return value

    def clean_contact(self):
        value = self.cleaned_data.get("contact", "").strip()
        if not value:
            return value  # allowed when portal_user_id is present; clean() checks the rest
        phone = re.sub(r"[\s()+-]", "", value)
        if not re.fullmatch(r"\d{7,15}", phone):
            try:
                validate_email(value)
            except forms.ValidationError:
                raise forms.ValidationError("Enter a valid email or phone number.")
        return value

    def clean(self):
        data = super().clean()
        # A ticket must belong to a portal user, or carry a name and contact so we can reply.
        if not data.get("portal_user_id") and not (data.get("name") and data.get("contact")):
            raise forms.ValidationError("Name and contact are required.")
        return data
