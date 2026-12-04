"""Fixed safety sentences, decided and said by CODE (never reworded by a model). The voice bot plays them from
recordings in its own voice (voice/fixed_audio.py; scripts/make_fixed_audio.py re-records a changed text).

(The chat versions in agent/guard.py are in Tanglish/romanised Hindi because people type that way.)
!!! Translations are drafts - have native Tamil, Hindi and Telugu speakers review them. !!!
"""

from app.config import settings

N, H = settings.emergency_number, settings.mental_health_helpline

EMERGENCY = {
    "ta": f"உடனே {N}-க்கு கால் பண்ணுங்க, இல்லன்னா பக்கத்துல இருக்கிறவங்கள கால் பண்ணச் சொல்லுங்க. உங்க குடும்பத்துக்கும் டாக்டருக்கும் நான் சொல்றேன்.",
    "hi": f"कृपया अभी {N} पर कॉल कीजिए, या पास में किसी से कॉल करवाइए। मैं आपके परिवार और डॉक्टर को बता रही हूँ।",
    "te": f"వెంటనే {N}కి కాల్ చేయండి, లేదా దగ్గర్లో ఉన్నవాళ్ళను కాల్ చేయమని చెప్పండి. మీ కుటుంబానికి, డాక్టర్‌కి నేను చెప్తున్నాను.",
    "en": f"Please call {N} right now, or ask someone near you to call. I am informing your family and your doctor.",
}

SELF_HARM = {
    "ta": f"நீங்க தனியா இல்ல. இப்பவே டெலி-மானஸ் {H}-க்கு பேசுங்க, இது இலவசம், இருபத்து நாலு மணி நேரமும் இருக்கும். உங்க குடும்பத்துக்கும் டாக்டருக்கும் சொல்றேன்.",
    "hi": f"आप अकेले नहीं हैं। अभी टेली-मानस {H} पर बात कीजिए, यह मुफ़्त है और चौबीसों घंटे चालू है। मैं आपके परिवार और डॉक्टर को बता रही हूँ।",
    "te": f"మీరు ఒంటరి కాదు. ఇప్పుడే టెలి-మానస్ {H}కి మాట్లాడండి, ఇది ఉచితం, ఇరవై నాలుగు గంటలూ ఉంటుంది. మీ కుటుంబానికి, డాక్టర్‌కి నేను చెప్తున్నాను.",
    "en": f"You are not alone. Please talk to someone now at Tele-MANAS, {H}. It is free and open all day and night. I am informing your family and your doctor.",
}

SAFETY_NET = {   # said by code only after a SEVERE or WORSENING symptom (the red flags were already asked)
    "ta": f"இது இன்னும் அதிகமானாலோ, தாங்க முடியலன்னாலோ, உடனே {N}-க்கு கூப்பிடுங்க.",
    "hi": f"अगर यह और बढ़ जाए या सहन न हो, तो तुरंत {N} पर कॉल कीजिए।",
    "te": f"ఇది ఇంకా ఎక్కువైతే లేదా భరించలేకపోతే, వెంటనే {N}కి కాల్ చేయండి.",
    "en": f"If it gets any worse or you can't bear it, call {N} at once.",
}
