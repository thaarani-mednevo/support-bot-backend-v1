from django.core.management.base import BaseCommand

from support import knowledge, voice


class Command(BaseCommand):
    help = "Make the voice audio of every FAQ answer once, so FAQ answers are instant in voice mode."

    def handle(self, *args, **options):
        made = skipped = failed = 0
        faqs = knowledge.load()["faqs"]
        for n, faq in enumerate(faqs, 1):
            self.stdout.write(f"[{n}/{len(faqs)}] {faq['id']} ...", ending=" ")
            self.stdout.flush()
            try:
                if voice.pregenerate(knowledge.fill(faq["answer"])):
                    made += 1
                    self.stdout.write("made")
                else:
                    skipped += 1
                    self.stdout.write("already there")
            except Exception as exc:  # network or timeout: run the command again, it continues
                failed += 1
                self.stdout.write(f"FAILED ({type(exc).__name__})")
        self.stdout.write(f"done: {made} made, {skipped} already there, {failed} failed")