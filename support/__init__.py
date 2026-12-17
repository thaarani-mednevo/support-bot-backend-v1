from django.core.management.base import BaseCommand

from support import knowledge, voice


class Command(BaseCommand):
    help = "Make the voice audio of every FAQ answer once, so FAQ answers are instant in voice mode."

    def handle(self, *args, **options):
        made = skipped = failed = 0
        for faq in knowledge.load()["faqs"]:
            try:
                if voice.pregenerate(knowledge.fill(faq["answer"])):
                    made += 1
                else:
                    skipped += 1
            except Exception as exc:  # network or timeout: run the command again, it continues
                failed += 1
                self.stderr.write(f"{faq['id']}: {type(exc).__name__}")
        self.stdout.write(f"done: {made} made, {skipped} already there, {failed} failed")