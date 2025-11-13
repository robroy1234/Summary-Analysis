# open_source_nlp.py
import sys
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
# You could instead pick LsaSummarizer, LuhnSummarizer etc

# Ensure necessary downloads
nltk.download('vader_lexicon')

class OpenSourceTextAnalyzer:
    def __init__(self, summary_sentences: int = 3):
        self.summary_sentences = summary_sentences
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

    def summarize(self, text: str) -> str:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LexRankSummarizer()
        summary_sentences = summarizer(parser.document, self.summary_sentences)
        return " ".join(str(s) for s in summary_sentences)

    def sentiment(self, text: str) -> dict:
        """
        Returns sentiment scores: {neg, neu, pos, compound}
        """
        return self.sentiment_analyzer.polarity_scores(text)

    def analyze(self, text: str) -> dict:
        return {
            "summary": self.summarize(text),
            "sentiment": self.sentiment(text),
        }

if __name__ == "__main__":
    sample = (
        "The company reported strong quarterly earnings, beating analyst expectations on both revenue "
        "and net income. However, management warned of potential headwinds in the coming year due to "
        "macroeconomic uncertainty and rising costs. Investors reacted cautiously, with the stock "
        "ending the day slightly higher after volatile trading."
    )

    analyzer = OpenSourceTextAnalyzer(summary_sentences=2)
    result = analyzer.analyze(sample)
    print("Summary:", result["summary"])
    print("Sentiment:", result["sentiment"])
