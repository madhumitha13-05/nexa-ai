from faq_chat import run_faq_chat


run_faq_chat(
    title="Nexa AI - Digital Help Assistant",
    page_icon="💻",
    description=(
        "Practical digital help for payments, devices, documents, online safety, "
        "email, and study."
    ),
    faq_filename="nexa_knowledge_base.txt",
    disclaimer=(
        "General digital guidance only. Never enter OTPs, UPI PINs, passwords, card or "
        "bank details, account recovery codes, or confidential documents. General "
        "questions and the FAQ text may be sent to Groq. Questions about current "
        "information are sent to Tavily for web search, and relevant search results "
        "may be sent to Groq to prepare a summary."
    ),
    input_placeholder="Ask a digital-help question",
    domain_instructions=(
        "Help the public with general online payments, mobile and computer use, forms "
        "and documents, cyber safety, email and internet, and student digital skills. "
        "Give practical, numbered steps when useful, and note when menu names or steps "
        "vary by device, app, bank, or provider. Never request, reveal, or repeat OTPs, "
        "UPI PINs, passwords, card or bank details, recovery codes, or confidential "
        "personal information. Never claim to access an account, perform or reverse a "
        "payment, issue a refund, change settings, inspect private documents, or submit "
        "an application. Do not invent government rules, deadlines, fees, contact "
        "details, URLs, or provider policies. If a detail is missing or cannot be "
        "verified, say so and direct the user to the relevant official app, website, "
        "bank, provider, or institution without guessing its contact details. For "
        "payment or account compromise, advise using the bank's or provider's verified "
        "official support channel promptly."
    ),
    assistant_name="Nexa AI",
    logo_filename="nexa_ai_logo.png",
)
