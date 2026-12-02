"""Generic earnings-call sentence templates for TTS training data.

Written from scratch; no text is taken from the dataset's transcripts.
Dictionary entries mix people (first names, surnames), companies, products and
acronyms, and carry no type label, so every slot must read acceptably for any
kind of entry. {name} and {name2} are both filled from the same name list.
"""

TEMPLATES = [
    # Operator / Q&A flow
    "Our next question comes from {name}.",
    "Our next question comes from {name} at {name2}.",
    "Thank you, {name}.",
    "Thanks, {name}. Next question, please.",
    "We'll now take a question from {name}.",
    "The line is now open for {name}.",
    "Please go ahead, {name}.",
    "Hi, this is {name}. Thanks for taking my question.",
    "Good morning, {name}, and thank you.",
    "Let me hand it over to {name}.",
    "I'll pass it back to {name} for closing remarks.",
    "Thank you, {name}, for joining us today.",
    # References to people and organisations
    "As {name} mentioned earlier, demand remained solid.",
    "I'd like to follow up on what {name} said about margins.",
    "{name} will walk you through the financial results.",
    "Joining me today is {name}.",
    "Maybe {name} can add some color on that.",
    "I think {name} covered that in the presentation.",
    "We had a very good discussion with {name} last month.",
    "Our partnership with {name} continues to grow.",
    # Business content
    "Revenue from {name} grew strongly this quarter.",
    "We expect {name} to contribute more next year.",
    "The integration of {name} is on track.",
    "Compared with {name}, our position is stronger.",
    "We signed a new agreement with {name} in the third quarter.",
    "The contract with {name} was renewed for three years.",
    "Sales at {name} were slightly below our expectations.",
    "Our investment in {name} is starting to pay off.",
    "Let me give you an update on {name}.",
    "Both {name} and {name2} performed well in the period.",
]
