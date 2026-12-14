#!/usr/bin/env python3
"""
VoixExpress Phonetic Engine, Darija Vocalizer & Darija+French Combiner (v2.2).

Automatically prepares mixed Moroccan Darija + French scripts for AI voiceover
models (ElevenLabs v4 / v3, Magnific audio_tts, Neural Multilingual TTS):
  1. Idempotently unwraps any mid-sentence voice-switch tags ([French accent],
     [warm, calm Moroccan Arabic voice]) and [pause 0.15s] micro-pauses so
     bilingual Darija + French sentences flow continuously without choppy breaks.
  2. Normalizes Moroccan proclitics (فـ / بـ / لـ / كَـ / وَ), percentages (100% -> مِيَّة فالمِيَّة),
     and verb orthography (كاتـ -> كتـ, Darija plural -وا -> -و).
  3. Contextually resolves singular vs. plural French loanwords written in Arabic script
     (الفوندور -> le vendeur vs لفوندور / لي فوندور -> les vendeurs, والسكان -> وَ le scan,
      لكوموند -> les commandes vs لكل كوموند -> لكل commande, لي بوان رولي -> les points relais, etc.).
  4. Expands uppercase French logistics/tech acronyms (BR-C, BL, BR, CIN, RIB, SAV, COD,
     SMS, GPS, QR, PDF, OTP, TTC) with silent-'h' hiatus blockers so TTS never reads English letters.
  5. Applies Smooth CVC Moroccan Darija Vocalization (تشكيل مغربي بدون التقاء ساكنين) to 75+
     high-risk Darija homographs, verbs, possessives, and construct-state nouns before French spans.
  6. Keeps French/Latin phrases inline in the same continuous sentence (no mid-sentence
     [French accent] or [pause 0.15s] breaks), preserving only the single opening voice tag
     and paragraph-level [pause 1s] breaks.
  7. Runs an automated phonetic audit (--check / --report / --json) to flag any remaining traps.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

OPEN_VOICE = "[warm, calm, supportive Moroccan Arabic corporate voice]"
RETURN_AR = "[warm, calm Moroccan Arabic voice]"
FR_TAG = "[French accent]"

# Arabic letters + diacritics + tatweel character class for accurate token boundaries
AR_CHAR = r"\u0621-\u064A\u0671-\u06D3\u064B-\u065F\u0670"
AB_L = rf"(?<![{AR_CHAR}])"
AB_R = rf"(?![{AR_CHAR}])"

LATIN_CHARS = r"A-Za-zÀ-ÖØ-öø-ÿŒœ"


@dataclass
class FixRecord:
    category: str
    before: str
    after: str
    count: int


@dataclass
class LintWarning:
    rule: str
    excerpt: str
    suggestion: str


# ---------------------------------------------------------------------------
# 1. MOROCCAN PROCLITICS, ORTHOGRAPHY & NUMBER NORMALIZATION
# ---------------------------------------------------------------------------
PROCLITIC_AND_ORTHO_RULES: list[tuple[str, str, str]] = [
    # Percentages & common numeral phrases that trigger Fusha if left raw
    (r"100\s*%", "مِيَّة فالمِيَّة", "percentage_darija"),
    (r"(?<!\d)24\s+ساعة", "رْبْعَة وعْشْرِينْ ساعة", "number_darija"),
    (r"(?<!\d)48\s+ساعة", "ثْمْنْيَة ورْبْعِينْ ساعة", "number_darija"),
    # Attach فی / فـ / بـ / لـ cleanly onto Arabic words (prevents reading letter names فاء / لام)
    (rf"{AB_L}(?:و)?في المحور{AB_R}", lambda m: ("وفالمحور" if m.group(0).startswith("و") else "فالمحور"), "proclitic"),
    (rf"{AB_L}فـ\s*المحور{AB_R}", "فالمحور", "proclitic"),
    (rf"{AB_L}وفـ\s*المحور{AB_R}", "وفالمحور", "proclitic"),
    (rf"{AB_L}(?:و)?في العدد{AB_R}", lambda m: ("وفالعدد" if m.group(0).startswith("و") else "فالعدد"), "proclitic"),
    (rf"{AB_L}فـ\s*العدد{AB_R}", "فالعدد", "proclitic"),
    (rf"{AB_L}(?:و)?في قلب{AB_R}", lambda m: ("وفقلب" if m.group(0).startswith("و") else "فقلب"), "proclitic"),
    (rf"{AB_L}فـ\s*قلب{AB_R}", "فقلب", "proclitic"),
    (rf"{AB_L}(?:و)?في الفريق{AB_R}", lambda m: ("وفالفريق" if m.group(0).startswith("و") else "فالفريق"), "proclitic"),
    (rf"{AB_L}فـ\s*الفريق{AB_R}", "فالفريق", "proclitic"),
    (rf"{AB_L}(?:و)?في الأخير{AB_R}", lambda m: ("وفالأخير" if m.group(0).startswith("و") else "فالأخير"), "proclitic"),
    (rf"{AB_L}فـ\s*الأخير{AB_R}", "فالأخير", "proclitic"),
    (rf"{AB_L}وفـ\s*الأخير{AB_R}", "وفالأخير", "proclitic"),
    (rf"{AB_L}(?:و)?في العمل{AB_R}", lambda m: ("وفالعمل" if m.group(0).startswith("و") else "فالعمل"), "proclitic"),
    (rf"{AB_L}فـ\s*العمل{AB_R}", "فالعمل", "proclitic"),
    (rf"{AB_L}(?:و)?في الحساب{AB_R}", lambda m: ("وفالحساب" if m.group(0).startswith("و") else "فالحساب"), "proclitic"),
    (rf"{AB_L}فـ\s*الحساب{AB_R}", "فالحساب", "proclitic"),
    (rf"{AB_L}(?:و)?في حالة{AB_R}", lambda m: ("وفحالة" if m.group(0).startswith("و") else "فحالة"), "proclitic"),
    (rf"{AB_L}فـ\s*حالة{AB_R}", "فحالة", "proclitic"),
    (rf"{AB_L}وفـ\s*نفس{AB_R}", "وفنفس", "proclitic"),
    (rf"{AB_L}(?:و)?في نفس{AB_R}", lambda m: ("وفنفس" if m.group(0).startswith("و") else "فنفس"), "proclitic"),
    (rf"{AB_L}فـ\s*نفس{AB_R}", "فنفس", "proclitic"),
    (rf"{AB_L}(?:و)?فْ?لَ?ا(?:ئِ?|يْ?)حَ?ة{AB_R}", lambda m: ("وفِي لَائِحَة" if m.group(0).startswith("و") else "فِي لَائِحَة"), "proclitic"),
    (rf"{AB_L}(?:و)?فـ\s*لَ?ا(?:ئِ?|يْ?)حَ?ة{AB_R}", lambda m: ("وفِي لَائِحَة" if m.group(0).startswith("و") else "فِي لَائِحَة"), "proclitic"),
    (rf"{AB_L}في تطبيق{AB_R}", "فْتَطْبِيقْ", "proclitic"),
    (rf"{AB_L}فـ\s*تطبيق{AB_R}", "فْتَطْبِيقْ", "proclitic"),
    (rf"{AB_L}فـ\s*وكالات{AB_R}", "فْوِكَالَاتْ", "proclitic"),
    (rf"{AB_L}وفـ\s*وكالات{AB_R}", "وفْوِكَالَاتْ", "proclitic"),
    (rf"{AB_L}لـ\s*ثمانية{AB_R}", "لثمانية", "proclitic"),
    (rf"{AB_L}لـ\s*أربع{AB_R}", "لأربع", "proclitic"),
    # Normalize stretched كاتـ -> كتـ on Darija present verbs
    (rf"{AB_L}(و?)كات([{AR_CHAR}]{{2,}}){AB_R}", r"\1كت\2", "darija_ortho"),
    # Strip silent Fusha plural alif (-وا -> -و) on unambiguous Darija كـ/نـ verbs
    (rf"{AB_L}(و?(?:كي|كت|غادي ن|غادي ي|باش ن|باش ي)[{AR_CHAR}]{{2,}}?)وا{AB_R}", r"\1و", "darija_ortho"),
]


# ---------------------------------------------------------------------------
# 2. CONTEXTUAL DARIJA-FRENCH LOANWORD & BRAND CONVERSIONS
# ---------------------------------------------------------------------------
# Brand & multi-word UI terms first (longest match wins)
LOANWORD_RULES: list[tuple[str, object, str]] = [
    (rf"{AB_L}(?:في|فـ)\s*إكسبريس\s*إكسبريس{AB_R}", "فـ ExpressCourier", "french_loanword"),
    (rf"{AB_L}(و?)إكسبريس\s*إكسبريس{AB_R}", lambda m: ("وَ ExpressCourier" if m.group(1) else "ExpressCourier"), "french_loanword"),
    (rf"{AB_L}(و?)إكسبريسيوم{AB_R}", lambda m: ("وَ Expressium" if m.group(1) else "Expressium"), "french_loanword"),
    (rf"{AB_L}(?:في|فـ)\s*لي\s*بوان\s*رولي{AB_R}", "فـ les points relais", "french_loanword"),
    (rf"{AB_L}وفـ\s*لي\s*بوان\s*رولي{AB_R}", "وفـ les points relais", "french_loanword"),
    (rf"{AB_L}وفـ\s*Les\s+points\s+relais\b", "وفـ les points relais", "french_loanword"),
    (rf"{AB_L}(و?)(?:لي\s*بوان\s*رولي|لبوان\s*رولي){AB_R}", lambda m: ("وَ les points relais" if m.group(1) else "les points relais"), "french_loanword"),
    (rf"{AB_L}بون\s*دو\s*ريسيبسيون{AB_R}", "bon de réception", "french_loanword"),
    (rf"{AB_L}(?:لو\s*)?بون\s*دو\s*راماساج{AB_R}", "le bon de ramassage", "french_loanword"),
    (rf"{AB_L}(و?)(?:لكوموند|لي\s*كوموند)\s*روتور{AB_R}", lambda m: ("وَ les commandes retour" if m.group(1) else "les commandes retour"), "french_loanword"),
    (rf"{AB_L}(و?)(?:لي\s*روتور|لروتور){AB_R}", lambda m: ("وَ les retours" if m.group(1) else "les retours"), "french_loanword"),
    (rf"{AB_L}(و?)الروتور{AB_R}", lambda m: ("وَ le retour" if m.group(1) else "le retour"), "french_loanword"),
    (rf"{AB_L}(و?)(?:لي\s*سيتواسيون|سيتواسيون){AB_R}", lambda m: ("وَ les situations" if m.group(1) else "les situations"), "french_loanword"),
    # Singular vs. Plural Vendeur disambiguation
    (rf"عليه\s+(?:الفوندور|لفوندور){AB_R}", "عْلِيهْ le vendeur", "french_loanword"),
    (rf"كان\s+(?:الفوندور|لفوندور){AB_R}", "كان le vendeur", "french_loanword"),
    (rf"هاد\s+(?:الفوندور|لفوندور){AB_R}", "هاد le vendeur", "french_loanword"),
    (rf"كل\s+فوندور{AB_R}", "كُلّ vendeur", "french_loanword"),
    (rf"{AB_L}(و?)لي\s*فوندور{AB_R}", lambda m: ("وَ les vendeurs" if m.group(1) else "les vendeurs"), "french_loanword"),
    (rf"{AB_L}(و?)لفوندور{AB_R}", lambda m: ("وَ les vendeurs" if m.group(1) else "les vendeurs"), "french_loanword"),
    (rf"{AB_L}(و?)الفوندور{AB_R}", lambda m: ("وَ le vendeur" if m.group(1) else "le vendeur"), "french_loanword"),
    # Scan homograph disambiguation (السكان / والسكان / لو سكان / سكان)
    (rf"{AB_L}فالسكان{AB_R}", "فـ le scan", "french_loanword"),
    (rf"{AB_L}بالسكان{AB_R}", "بِـ le scan", "french_loanword"),
    (rf"{AB_L}(و?)(?:السكان|لو\s*سكان){AB_R}", lambda m: ("وَ le scan" if m.group(1) else "le scan"), "french_loanword"),
    (rf"{AB_L}(و?)سكان{AB_R}", lambda m: ("وَ scan" if m.group(1) else "scan"), "french_loanword"),
    # Commandes singular vs. plural
    (rf"{AB_L}(لكل|كل|أي|هاد)\s+كوموند{AB_R}", r"\1 commande", "french_loanword"),
    (rf"{AB_L}(و?)(?:لكوموند|لي\s*كوموند){AB_R}", lambda m: ("وَ les commandes" if m.group(1) else "les commandes"), "french_loanword"),
    # Colis, Clients, Livreurs, Ramasseurs, Apps
    (rf"{AB_L}(و?)لي\s*كولي{AB_R}", lambda m: ("وَ les colis" if m.group(1) else "les colis"), "french_loanword"),
    (rf"{AB_L}(و?)الكولي{AB_R}", lambda m: ("وَ le colis" if m.group(1) else "le colis"), "french_loanword"),
    (rf"{AB_L}(و?)لي\s*كليان{AB_R}", lambda m: ("وَ les clients" if m.group(1) else "les clients"), "french_loanword"),
    (rf"{AB_L}(و?)الكليان{AB_R}", lambda m: ("وَ le client" if m.group(1) else "le client"), "french_loanword"),
    (rf"{AB_L}(و?)لي\s*ليفرور{AB_R}", lambda m: ("وَ les livreurs" if m.group(1) else "les livreurs"), "french_loanword"),
    (rf"{AB_L}(و?)الليفرور{AB_R}", lambda m: ("وَ le livreur" if m.group(1) else "le livreur"), "french_loanword"),
    (rf"{AB_L}(و?)لي\s*راماسور{AB_R}", lambda m: ("وَ les ramasseurs" if m.group(1) else "les ramasseurs"), "french_loanword"),
    (rf"{AB_L}(?:جوجل|كوكل)\s*مابس{AB_R}", "Google Maps", "french_loanword"),
    (r"\bGoogle\s+maps\b", "Google Maps", "french_loanword"),
    (rf"{AB_L}(و?)كويز{AB_R}", lambda m: ("وَ quiz" if m.group(1) else "quiz"), "french_loanword"),
    # Arabic-governed ramassage construct state -> keep smooth Darija sukūn so zero Fusha kasra
    (rf"{AB_L}(و?)الراماساج{AB_R}", r"\1الرَّامَاسَاجْ", "darija_french_hybrid"),
    (rf"{AB_L}طلب\s+راماساج{AB_R}", "طَلَبْ رَامَاسَاجْ", "darija_french_hybrid"),
]


# ---------------------------------------------------------------------------
# 3. FRENCH UPPERCASE ACRONYMS (HIATUS-BLOCKED LETTER SPELLING)
# ---------------------------------------------------------------------------
ACRONYM_RULES: list[tuple[str, str]] = [
    (r"\bBR-C\b", "Bé Hèr Cé"),
    # Audio-verified on ElevenLabs v4: /ky.ɛʁ/ collapses to "كير" and "رَمْز Ku Hèr" spells "K-U-H-E-R".
    # Vocalized Arabic كْيُو آرْ is 100% crisp and immune to letter-by-letter spelling.
    (r"/ky\.ɛʁ/", "كْيُو آرْ"),
    (r"\bKu\s+Hèr\s+[Cc]ode\b", "كُودْ كْيُو آرْ"),
    (r"\bKu\s+Hèr\b", "كْيُو آرْ"),
    (r"\bQR\s+[Cc]ode\b", "كُودْ كْيُو آرْ"),
    (r"\b[Cc]ode\s+QR\b", "كُودْ كْيُو آرْ"),
    (r"\bQR\b", "كْيُو آرْ"),
    (r"\bGPS\b", "Gé Pé Èsse"),
    (r"\bSMS\b", "Èsse Ème Èsse"),
    (r"\bCIN\b", "Cé Hi Ène"),
    (r"\bRIB\b", "Èr Hi Bé"),
    (r"\bSAV\b", "Èsse Ha Vé"),
    (r"\bCOD\b", "Cé Ho Dé"),
    (r"\bPDF\b", "Pé Dé Èfe"),
    (r"\bOTP\b", "Ho Té Pé"),
    (r"\bTTC\b", "Té Té Cé"),
    (r"\bBL\b", "Bé Hèl"),
]


# ---------------------------------------------------------------------------
# 4. SMOOTH CVC MOROCCAN DARIJA VOCALIZER (ZERO DOUBLE-SUKŪN STUTTER)
# ---------------------------------------------------------------------------
DARIJA_VOCALIZATION_RULES: list[tuple[str, str]] = [
    # Critical Classical Fusha kasra/tanwin traps
    (rf"{AB_L}حتى\s+لإرجاعهم{AB_R}", "حْتّى لْإِرْجَاعْهُمْ"),
    (rf"{AB_L}لإرجاعهم{AB_R}", "لْإِرْجَاعْهُمْ"),
    (rf"{AB_L}حتى\s+لإرجاع{AB_R}", "حْتّى لْإِرْجَاعْ"),
    (rf"{AB_L}(و?)المركبات{AB_R}", r"\1المَرْكَبات"),
    (rf"{AB_L}(و?)الاطلاع{AB_R}", r"\1الاطِّلَاعْ"),
    # Modal "can" (prevents Fusha تُقَدِّرُ = estimates)
    (rf"{AB_L}(و?)كتقدر{AB_R}", r"\1كَتَقْدَرْ"),
    (rf"{AB_L}(و?)كيقدر{AB_R}", r"\1كَيْقْدَرْ"),
    (rf"{AB_L}(و?)تقدر{AB_R}", r"\1تَقْدَرْ"),
    (rf"{AB_L}(و?)يقدر{AB_R}", r"\1يَقْدَرْ"),
    (rf"{AB_L}(و?)نقدرو{AB_R}", r"\1نَقْدْرُو"),
    (rf"{AB_L}(و?)تقدرو{AB_R}", r"\1تَقْدْرُو"),
    (rf"{AB_L}(و?)يقدرو{AB_R}", r"\1يَقْدْرُو"),
    # Verbs with high Fusha homograph collision
    (rf"{AB_L}(و?)كتولي{AB_R}", r"\1كَتْوَلِّي"),
    (rf"{AB_L}(و?)كيولي{AB_R}", r"\1كَيْوَلِّي"),
    (rf"{AB_L}(و?)تولي{AB_R}", r"\1تْوَلِّي"),
    (rf"{AB_L}(و?)كتبني{AB_R}", r"\1كَتْبْنِي"),
    (rf"{AB_L}(و?)كتدخل{AB_R}", r"\1كَتَدْخُلْ"),
    (rf"{AB_L}(و?)كيدخل{AB_R}", r"\1كَيْدْخُلْ"),
    (rf"{AB_L}(و?)كتظهر{AB_R}", r"\1كَتَظْهَرْ"),
    (rf"{AB_L}(و?)كيظهر{AB_R}", r"\1كَيْظْهَرْ"),
    (rf"{AB_L}(و?)كتضغط{AB_R}", r"\1كَتَضْغَطْ"),
    (rf"{AB_L}(و?)كيضغط{AB_R}", r"\1كَيْضْغَطْ"),
    (rf"{AB_L}(و?)كيبانو{AB_R}", r"\1كَيْبَانُو"),
    (rf"{AB_L}(و?)كيبان{AB_R}", r"\1كَيْبَانْ"),
    (rf"{AB_L}(و?)تعرضو{AB_R}", r"\1تَعْرْضُو"),
    (rf"{AB_L}(و?)كتعرض{AB_R}", r"\1كَتَعْرَضْ"),
    (rf"{AB_L}(و?)تفتح{AB_R}", r"\1تَفْتَحْ"),
    (rf"{AB_L}(و?)كتفتح{AB_R}", r"\1كَتَفْتَحْ"),
    (rf"{AB_L}(و?)تنظم{AB_R}", r"\1تْنَظَّمْ"),
    (rf"{AB_L}(و?)كينظم{AB_R}", r"\1كَيْنَظَّمْ"),
    (rf"{AB_L}(و?)كتنظم{AB_R}", r"\1كَتْنَظَّمْ"),
    (rf"{AB_L}(و?)تحدد{AB_R}", r"\1تْحَدَّدْ"),
    (rf"{AB_L}(و?)كتحدد{AB_R}", r"\1كَتْحَدَّدْ"),
    (rf"{AB_L}(و?)كيسهل{AB_R}", r"\1كَيْسَهَّلْ"),
    (rf"{AB_L}(و?)يسهل{AB_R}", r"\1يْسَهَّلْ"),
    (rf"{AB_L}(و?)تفرج{AB_R}", r"\1تْفَرَّجْ"),
    (rf"{AB_L}(و?)نتأكدو{AB_R}", r"\1نَتْأَكَّدُو"),
    (rf"{AB_L}(و?)تأكد{AB_R}", r"\1تْأَكَّدْ"),
    (rf"{AB_L}(و?)كتواجه{AB_R}", r"\1كَتْوَاجَهْ"),
    (rf"{AB_L}(و?)نكتاشفو{AB_R}", r"\1نَكْتَاشْفُو"),
    (rf"{AB_L}(و?)نتعرفو{AB_R}", r"\1نَتْعَرَّفُو"),
    (rf"{AB_L}(و?)نشوفو{AB_R}", r"\1نْشُوفُو"),
    (rf"{AB_L}(و?)ندوزو{AB_R}", r"\1نْدُوزُو"),
    (rf"{AB_L}(و?)نركزو{AB_R}", r"\1نْرَكَّزُو"),
    (rf"{AB_L}(و?)نواكبو{AB_R}", r"\1نْوَاكْبُو"),
    (rf"{AB_L}(و?)نمشيو{AB_R}", r"\1نَمْشِيو"),
    (rf"{AB_L}(و?)تبقى{AB_R}", r"\1تَبْقَى"),
    (rf"{AB_L}(و?)كتقلب{AB_R}", r"\1كَتْقَلَّبْ"),
    (rf"{AB_L}(و?)كيقلب{AB_R}", r"\1كَيْقَلَّبْ"),
    (rf"{AB_L}(و?)كتعيط{AB_R}", r"\1كَتْعَيَّطْ"),
    (rf"{AB_L}(و?)تعيط{AB_R}", r"\1تْعَيَّطْ"),
    (rf"{AB_L}(و?)كتصيفط{AB_R}", r"\1كَتْصَيْفَطْ"),
    (rf"{AB_L}(و?)تصيفط{AB_R}", r"\1تْصَيْفَطْ"),
    (rf"{AB_L}(و?)كتسول{AB_R}", r"\1كَتْسَوَّلْ"),
    (rf"{AB_L}(و?)تسول{AB_R}", r"\1تْسَوَّلْ"),
    (rf"{AB_L}رد\s+البال{AB_R}", "رَدّ البَالْ"),
    # Core Darija connectors, adverbs & particles
    (rf"{AB_L}(و?)بلا{AB_R}", r"\1بِلَا"),
    (rf"{AB_L}(و?)دابا{AB_R}", r"\1دَابَا"),
    (rf"{AB_L}(و?)باش{AB_R}", r"\1بَاشْ"),
    (rf"{AB_L}(و?)حيت{AB_R}", r"\1حِيتْ"),
    (rf"{AB_L}(و?)ملي{AB_R}", r"\1مِلِّي"),
    (rf"{AB_L}(و?)مْلِّي{AB_R}", r"\1مِلِّي"),
    (rf"{AB_L}(و?)بلي{AB_R}", r"\1بْلِّي"),
    (rf"{AB_L}(و?)علاش{AB_R}", r"\1عْلَاشْ"),
    (rf"{AB_L}(و?)كيفاش{AB_R}", r"\1كِيفَاشْ"),
    (rf"{AB_L}(و?)فوقاش{AB_R}", r"\1فُوقَاشْ"),
    (rf"{AB_L}(و?)شحال{AB_R}", r"\1شْحَالْ"),
    (rf"{AB_L}(و?)هادشي{AB_R}", r"\1هَادْشِي"),
    (rf"{AB_L}(و?)داكشي{AB_R}", r"\1دَاكْشِي"),
    (rf"{AB_L}(و?)بزاف{AB_R}", r"\1بْزَّافْ"),
    (rf"{AB_L}(و?)مزيان{AB_R}", r"\1مِزْيَانْ"),
    (rf"{AB_L}(و?)مزيانة{AB_R}", r"\1مِزْيَانَة"),
    (rf"{AB_L}(و?)دغيا{AB_R}", r"\1دَغْيَا"),
    (rf"{AB_L}(و?)خاصك{AB_R}", r"\1خَاصَّكْ"),
    (rf"{AB_L}(و?)خاصنا{AB_R}", r"\1خَاصْنَا"),
    (rf"{AB_L}(و?)خاصهم{AB_R}", r"\1خَاصْهُمْ"),
    (rf"{AB_L}(و?)كاينين{AB_R}", r"\1كَايْنِينْ"),
    (rf"{AB_L}(و?)كاينة{AB_R}", r"\1كَايْنَة"),
    (rf"{AB_L}(و?)كاين{AB_R}", r"\1كَايْنْ"),
    (rf"{AB_L}(و?)خدامين{AB_R}", r"\1خَدَّامِينْ"),
    (rf"{AB_L}(و?)خدام{AB_R}", r"\1خَدَّامْ"),
    (rf"{AB_L}(و?)قدامك{AB_R}", r"\1قُدَّامَكْ"),
    (rf"{AB_L}(و?)قدامو{AB_R}", r"\1قُدَّامُو"),
    (rf"{AB_L}(و?)بوحدها{AB_R}", r"\1بْوَحْدْهَا"),
    (rf"{AB_L}(و?)بوحدو{AB_R}", r"\1بْوَحْدُو"),
    (rf"{AB_L}(و?)بوحدك{AB_R}", r"\1بْوَحْدَكْ"),
    (rf"{AB_L}من\s+بعد\s+ما{AB_R}", "مِنْ بَعْد مَا"),
    (rf"{AB_L}من\s+بعد{AB_R}", "مِنْ بَعْد"),
    (rf"{AB_L}مِنْ\s+بَعْدْ{AB_R}", "مِنْ بَعْد"),
    (rf"{AB_L}قبل\s+ما{AB_R}", "قْبَلْ مَا"),
    # Audio-verified Field Driver / ElevenLabs v4 fixes (v2.2)
    (rf"{AB_L}(و?)الليترات{AB_R}", r"\1اللِّتَرَاتْ"),
    (rf"{AB_L}(و?)اللِّيتْرَاتْ{AB_R}", r"\1اللِّتَرَاتْ"),
    (rf"{AB_L}(و?)اللِّيتَرَاتْ{AB_R}", r"\1اللِّتَرَاتْ"),
    (rf"{AB_L}(و?)كيتم{AB_R}", r"\1كَيْتِمّ"),
    (rf"{AB_L}(و?)كَيْتِمْ{AB_R}", r"\1كَيْتِمّ"),
    (rf"{AB_L}(و?)الروايض{AB_R}", r"\1الرَّوَايَضْ"),
    (rf"{AB_L}(و?)الرْوَايَضْ{AB_R}", r"\1الرَّوَايَضْ"),
    (rf"{AB_L}(و?)كيبين\s+ليك{AB_R}", r"\1كَيْبَيَّن لِيكْ"),
    (rf"{AB_L}(و?)كَيْبَيَّنْ\s+لِيكْ{AB_R}", r"\1كَيْبَيَّن لِيكْ"),
    (rf"{AB_L}مباشرةً?\s+مع{AB_R}", "مُبَاشَرَةً مَعَ"),
    (rf"{AB_L}مُبَاشَرَةً\s+مْعَ{AB_R}", "مُبَاشَرَةً مَعَ"),
    (rf"{AB_L}الخاصة\s+بتفاصيل{AB_R}", "الخَاصَّه بِتَفَاصِيلْ"),
    (rf"{AB_L}الخَاصَّة\s+بْتَفَاصِيلْ?{AB_R}", "الخَاصَّه بِتَفَاصِيلْ"),
    (rf"{AB_L}المضخة\s+بيدك{AB_R}", "المِضَخَّه بِيَدَّكْ"),
    (rf"{AB_L}المِضَخَّة\s+بْيَدَّكْ{AB_R}", "المِضَخَّه بِيَدَّكْ"),
    (rf"{AB_L}الإدارة\s+للمقارنة{AB_R}", "الإِدَارَه لِلمُقَارَنَة"),
    (rf"{AB_L}الإِدَارَة\s+لِلمُقَارَنَة{AB_R}", "الإِدَارَه لِلمُقَارَنَة"),
    (rf"{AB_L}(و?ب?)التحديث(?=\s+ال)", r"\1التَّحْدِيث"),
    (rf"{AB_L}وسط\s+التطبيق{AB_R}", "وَسْطْ التطبيق"),
    # Darija possessives & prepositional pronouns (-hum / -u / -k sukūn lock)
    (rf"{AB_L}(و?)ديالهم{AB_R}", r"\1دْيَالْهُمْ"),
    (rf"{AB_L}(و?)ديالو{AB_R}", r"\1دْيَالُو"),
    (rf"{AB_L}(و?)ديالك{AB_R}", r"\1دْيَالَكْ"),
    (rf"{AB_L}(و?)ديالنا{AB_R}", r"\1دْيَالْنَا"),
    (rf"{AB_L}(و?)ديالها{AB_R}", r"\1دْيَالْهَا"),
    (rf"{AB_L}(و?)عندهم{AB_R}", r"\1عَنْدهُمْ"),
    (rf"{AB_L}(و?)عندو{AB_R}", r"\1عَنْدُو"),
    (rf"{AB_L}(و?)عندك{AB_R}", r"\1عَنْدَكْ"),
    (rf"{AB_L}(و?)معاهم{AB_R}", r"\1مْعَاهُمْ"),
    (rf"{AB_L}(و?)معاه{AB_R}", r"\1مْعَاهْ"),
    (rf"{AB_L}(و?)معاك{AB_R}", r"\1مْعَاكْ"),
    (rf"{AB_L}(و?)فيهم{AB_R}", r"\1فِيهُمْ"),
    (rf"{AB_L}(و?)فيه{AB_R}", r"\1فِيهْ"),
    (rf"{AB_L}(و?)بيهم{AB_R}", r"\1بِيهُمْ"),
    (rf"{AB_L}(و?)بيه{AB_R}", r"\1بِيهْ"),
    (rf"{AB_L}(و?)عليهم{AB_R}", r"\1عْلِيهُمْ"),
    (rf"{AB_L}(و?)عليه{AB_R}", r"\1عْلِيهْ"),
    (rf"{AB_L}(و?)عليك{AB_R}", r"\1عْلِيكْ"),
    (rf"{AB_L}(و?)ليهم{AB_R}", r"\1لِيهُمْ"),
    (rf"{AB_L}(و?)ليك{AB_R}", r"\1لِيكْ"),
    (rf"{AB_L}(و?)لينا{AB_R}", r"\1لِينَا"),
]


# Construct-state Arabic nouns standing immediately before a Latin/French span
# (prevents Classical Fusha genitive kasra like تطبيقِ Expressium or مواقعِ les vendeurs)
PRE_FRENCH_CONSTRUCT_NOUNS: list[tuple[str, str]] = [
    ("تطبيق", "تَطْبِيقْ"),
    ("واجهة", "وَاجِهَة"),
    ("خانة", "خَانَة"),
    ("معلومات", "مَعْلُومَاتْ"),
    ("مواقع", "مَوَاقِعْ"),
    ("موقع", "مَوْقِعْ"),
    ("وكالات", "وِكَالَاتْ"),
    ("وكالة", "وِكَالَة"),
    ("طريقة", "طَرِيقَة"),
    ("مرحلة", "مَرْحَلَة"),
    ("ديال", "دْيَالْ"),
    ("عند", "عَنْدْ"),
]

# R-ending Arabic words before French spans (vocalized cleanly before [pause 0.15s])
PRE_FRENCH_R_WORDS: list[tuple[str, str]] = [
    ("عَ?بْ?رَ?", "عَبْرَ"),
    ("تَ?دْ?بِ?يرْ?", "تَدْبِيرْ"),
    ("مسار", "مَسَارْ"),
    ("المسار", "المَسَارْ"),
    ("إطار", "إِطَارْ"),
    ("إشعار", "إِشْعَارْ"),
    ("اختيار", "اخْتِيَارْ"),
    ("تغيير", "تَغْيِيرْ"),
    ("تطوير", "تَطْوِيرْ"),
    ("تصوير", "تَصْوِيرْ"),
    ("أوامر", "أَوَامِرْ"),
    ("مباشر", "مُبَاشِرْ"),
    ("آخر", "آخِرْ"),
]

# Contiguous Latin/French phrase matcher (handles apostrophes l'application, d'envoi, hyphens, UI numbers)
LATIN_SPAN_RE = re.compile(
    rf"(?<![{LATIN_CHARS}\[])"
    rf"([{LATIN_CHARS}][{LATIN_CHARS}0-9'’\-]*(?:\s+(?:[{LATIN_CHARS}0-9][{LATIN_CHARS}0-9'’\-]*))*)"
    r"([،.,؛:]?)"
)


def _strip_existing_voixexpress_tags(text: str) -> str:
    """Idempotently unwrap legacy/existing voice & micro-pause tags while preserving paragraph pauses."""
    # Remove opening / return voice persona tags
    text = re.sub(
        r"\[(?:warm,\s*calm[^\]]*voice|French accent)\]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Remove 0.15s R-firewall micro-pauses (re-computed deterministically in Pass 6)
    text = re.sub(r"\[pause\s+0\.15s\]\s*", "", text, flags=re.IGNORECASE)
    return text


def _apply_rule_logged(
    text: str,
    pattern: str,
    repl: object,
    category: str,
    records: list[FixRecord],
) -> str:
    rx = re.compile(pattern)
    matches = list(rx.finditer(text))
    if not matches:
        return text

    pair_counts: dict[tuple[str, str], int] = {}
    for m in matches:
        before_s = m.group(0)
        after_s = repl(m) if callable(repl) else m.expand(str(repl))
        if before_s != after_s:
            key = (before_s, after_s)
            pair_counts[key] = pair_counts.get(key, 0) + 1

    new_text = rx.sub(repl, text)  # type: ignore[arg-type]
    for (b, a), cnt in pair_counts.items():
        records.append(FixRecord(category=category, before=b, after=a, count=cnt))
    return new_text


def normalize_voixexpress(raw_text: str) -> tuple[str, list[FixRecord]]:
    records: list[FixRecord] = []

    # Pass 0: Clean legacy tags so formatting is 100% idempotent
    text = _strip_existing_voixexpress_tags(raw_text.strip())

    # Stash remaining explicit tags (e.g. [pause 0.9s], [pause 1.1s]) so Latin regex never touches them
    stashed_tags: list[str] = []

    def _stash_pause(m: re.Match[str]) -> str:
        stashed_tags.append(m.group(0))
        return f"\uE000{len(stashed_tags) - 1}\uE001"

    text = re.sub(r"\[[^\]]+\]", _stash_pause, text)

    # Pass 1: Moroccan proclitics, percentages, verb orthography
    for pat, rep, cat in PROCLITIC_AND_ORTHO_RULES:
        text = _apply_rule_logged(text, pat, rep, cat, records)

    # Pass 2: Context-aware Darija-French loanwords & singular/plural resolution
    # Extra sentence-level check: if لفوندور appears in a clause containing ديالو, treat as singular le vendeur
    def _clause_singular_vendeur(m: re.Match[str]) -> str:
        prefix_w = "وَ " if m.group(1) else ""
        return f"{prefix_w}le vendeur"

    text = _apply_rule_logged(
        text,
        rf"{AB_L}(و?)(?:الفوندور|لفوندور){AB_R}(?=[^.!\n؟]*دْ?يَ?الُ?و)",
        _clause_singular_vendeur,
        "french_loanword_context",
        records,
    )
    for pat, rep, cat in LOANWORD_RULES:
        text = _apply_rule_logged(text, pat, rep, cat, records)

    # Pass 3: French uppercase acronyms -> silent-'h' hiatus-blocked French letter names
    for pat, rep in ACRONYM_RULES:
        text = _apply_rule_logged(text, pat, rep, "french_acronym", records)

    # Pass 4: Smooth CVC Moroccan Darija vocalizations
    for pat, rep in DARIJA_VOCALIZATION_RULES:
        text = _apply_rule_logged(text, pat, rep, "darija_vocalization", records)

    # Vocalize Arabic proclitics & lone conjunctions standing right before Latin words
    # Prevents TTS reading letter names ("كاف", "فاء", "باء", "لام", "واو")
    text = _apply_rule_logged(
        text,
        rf"{AB_L}كـ\s+(?=[{LATIN_CHARS}])",
        "كَـ ",
        "darija_french_junction",
        records,
    )
    text = _apply_rule_logged(
        text,
        rf"{AB_L}(?:في|فـ)\s+(?=[{LATIN_CHARS}])",
        "فـ ",
        "darija_french_junction",
        records,
    )
    text = _apply_rule_logged(
        text,
        rf"{AB_L}وفـ\s+(?=[{LATIN_CHARS}])",
        "وفـ ",
        "darija_french_junction",
        records,
    )
    text = _apply_rule_logged(
        text,
        rf"{AB_L}بـ\s+(?=[{LATIN_CHARS}])",
        "بِـ ",
        "darija_french_junction",
        records,
    )
    text = _apply_rule_logged(
        text,
        rf"{AB_L}لـ\s+(?=[{LATIN_CHARS}])",
        "لِـ ",
        "darija_french_junction",
        records,
    )
    text = _apply_rule_logged(
        text,
        rf"(?<=\s)و\s+(?=[{LATIN_CHARS}])",
        "وَ ",
        "darija_french_junction",
        records,
    )

    # Lowercase generic role noun after كَـ
    text = _apply_rule_logged(
        text,
        r"كَـ\s+Ramasseur\b",
        "كَـ ramasseur",
        "darija_french_junction",
        records,
    )

    # Vocalize construct-state Arabic nouns standing right before Latin words
    for raw_noun, voc_noun in PRE_FRENCH_CONSTRUCT_NOUNS:
        text = _apply_rule_logged(
            text,
            rf"{AB_L}(و?){raw_noun}(?=\s+[{LATIN_CHARS}])",
            rf"\1{voc_noun}",
            "pre_french_construct",
            records,
        )

    # Vocalize عبر before Arabic buffers too (عَبْرَ واجهة / عَبْرَ تتبع / عَبْرَ تَطْبِيقْ)
    text = _apply_rule_logged(
        text,
        rf"{AB_L}عبر(?=\s+(?:واجهة|وَاجِهَة|تتبع|خانة|خَانَة|تطبيق|تَطْبِيقْ))",
        "عَبْرَ",
        "darija_vocalization",
        records,
    )

    # Vocalize R-ending Arabic words right before Latin spans
    for raw_r, voc_r in PRE_FRENCH_R_WORDS:
        text = _apply_rule_logged(
            text,
            rf"{AB_L}(و?){raw_r}(?=\s+[{LATIN_CHARS}])",
            rf"\1{voc_r}",
            "pre_french_r_vocalize",
            records,
        )

    # Vocalize lone conjunction و after Latin words too (never read "واو")
    text = _apply_rule_logged(
        text,
        rf"(?<=[{LATIN_CHARS}])\s+و(?=\s)",
        " وَ",
        "darija_french_junction",
        records,
    )

    # Restore stashed pause tags
    for idx, tag in enumerate(stashed_tags):
        text = text.replace(f"\uE000{idx}\uE001", tag)

    # Clean redundant whitespace
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Ensure lone conjunction و trapped between two tags is always vocalized وَ (never read "واو")
    text = re.sub(r"(\])\s+و\s+(\[)", r"\1 وَ \2", text)

    # Pass 7: Paragraph framing & [pause 1s] pacing
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out_paras: list[str] = []
    for i, p in enumerate(paragraphs):
        if i == 0 and not p.startswith("["):
            p = f"{OPEN_VOICE} {p}"
        if i < len(paragraphs) - 1 and not re.search(r"\[pause [0-9.]+s\]\s*$", p):
            p = f"{p} [pause 1s]"
        out_paras.append(p)

    final_text = "\n\n".join(out_paras) + "\n"
    return final_text, records


# ---------------------------------------------------------------------------
# AUTOMATED PHONETIC LINTER (10-RULE PRE-TTS QUALITY GATE)
# ---------------------------------------------------------------------------
BANNED_RAW_HOMOGRAPHS = [
    ("السكان", "Use [French accent] le scan (Arabic السكان reads as 'inhabitants')"),
    ("لفوندور", "Use [French accent] les vendeurs / le vendeur (Arabic ف lacks [v])"),
    ("الفوندور", "Use [French accent] le vendeur (Arabic ف lacks [v])"),
    ("لكوموند", "Use [French accent] les commandes"),
    ("لي كوموند", "Use [French accent] les commandes"),
    ("لي فوندور", "Use [French accent] les vendeurs"),
    ("لي بوان رولي", "Use [French accent] les points relais"),
    ("بون دو ريسيبسيون", "Use [French accent] bon de réception"),
    ("سيتواسيون", "Use [French accent] les situations"),
    ("لإرجاعهم", "Vocalize as لْإِرْجَاعْهُمْ to block Classical Fusha لإرجاعِهِم"),
]


def lint_voixexpress(formatted_text: str) -> list[LintWarning]:
    warnings: list[LintWarning] = []

    # 1. Mid-sentence voice-switch tags cause choppy word-to-word pauses in ElevenLabs v4
    for m in re.finditer(r"\[(?:French accent|warm,\s*calm Moroccan Arabic voice)\]", formatted_text):
        warnings.append(
            LintWarning(
                "mid_sentence_voice_switch",
                m.group(0),
                "Remove mid-sentence voice-switch tags so Darija + French flow continuously in one breath.",
            )
        )

    # 2. Micro-pauses between Arabic and French words break sentence continuity
    for m in re.finditer(r"\[pause\s+0\.15s\]", formatted_text, flags=re.IGNORECASE):
        warnings.append(
            LintWarning(
                "mid_sentence_micro_pause",
                m.group(0),
                "Remove [pause 0.15s] between words so the sentence completes smoothly without hesitation.",
            )
        )

    # 3. Remaining Arabic homograph loanwords
    for bad_word, hint in BANNED_RAW_HOMOGRAPHS:
        if re.search(rf"{AB_L}و?{re.escape(bad_word)}{AB_R}", formatted_text):
            warnings.append(LintWarning("raw_homograph_loanword", bad_word, hint))

    # 4. Unexpanded uppercase acronyms inside text
    stripped_no_tags = re.sub(r"\[[^\]]+\]", "", formatted_text)
    for m in re.finditer(r"\b(BR-C|GPS|SMS|CIN|RIB|SAV|COD|QR|PDF|OTP|TTC)\b", stripped_no_tags):
        warnings.append(
            LintWarning(
                "unexpanded_acronym",
                m.group(0),
                "Spell uppercase acronym in French syllables with silent-'h' hiatus blockers.",
            )
        )

    # 5. Orphan single-letter Arabic proclitics or bare و next to Latin words
    for m in re.finditer(rf"(?<=\s)و\s+(?=[{LATIN_CHARS}])|(?<=[{LATIN_CHARS}])\s+و(?=\s)", stripped_no_tags):
        warnings.append(
            LintWarning("bare_waw_near_latin", m.group(0).strip(), "Vocalize lone conjunction as 'وَ' so TTS never says 'واو'.")
        )
    for m in re.finditer(rf"{AB_L}[فبلك]ـ\s+[{AR_CHAR}]", formatted_text):
        warnings.append(
            LintWarning("orphan_arabic_proclitic", m.group(0), "Attach proclitic directly onto the Arabic word.")
        )

    # 6. Raw digits outside [pause Xs] tags (risk of Classical Fusha number inflection)
    for m in re.finditer(r"\b\d+\b", stripped_no_tags):
        warnings.append(
            LintWarning(
                "raw_digits_in_script",
                m.group(0),
                "Write numbers in Moroccan Darija words (or French inside the sentence) so TTS avoids Fusha numerals.",
            )
        )

    # 7. Smooth CVC violation: consecutive sukūns (CْCْ) or shadda+sukūn (ّْ / ّْ) cause neural TTS stutter
    for m in re.finditer(r"[\u0621-\u064A]\u0652[\u0621-\u064A]\u0652", stripped_no_tags):
        warnings.append(
            LintWarning(
                "consecutive_sukun",
                m.group(0),
                "Remove one sukūn (Smooth CVC rule: never place two sukūns on consecutive Arabic consonants).",
            )
        )
    for m in re.finditer(r"[\u0621-\u064A](?:\u0651\u0652|\u0652\u0651)", stripped_no_tags):
        warnings.append(
            LintWarning(
                "shadda_sukun_clash",
                m.group(0),
                "Never combine shadda + sukūn on the same letter; remove the sukūn.",
            )
        )

    # 8. Raw IPA slashes (e.g. /ky.ɛʁ/ collapses to "كير" on ElevenLabs v4)
    for m in re.finditer(r"/[A-Za-zɑ-ʒˈˌ.\s]{2,20}/", stripped_no_tags):
        warnings.append(
            LintWarning(
                "raw_ipa_slashes",
                m.group(0),
                "Avoid raw IPA slashes in Arabic/French scripts (e.g., use كْيُو آرْ instead of /ky.ɛʁ/).",
            )
        )

    # 9. Capitalized short Latin tokens right after Arabic رَمْز (triggers letter-by-letter spelling like K-U-H-E-R)
    for m in re.finditer(r"رَ?مْ?زْ?\s+[A-Z][a-zÀ-ÿ]{1,4}\s+[A-Z][a-zÀ-ÿ]{1,4}", stripped_no_tags):
        warnings.append(
            LintWarning(
                "ramz_capitalized_latin_spelling",
                m.group(0),
                "Capitalized short Latin tokens after رَمْز trigger letter-by-letter spelling (e.g. K-U-H-E-R); use vocalized Arabic كْيُو آرْ.",
            )
        )

    # 10. Audio-verified ElevenLabs v4 traps: مْلِّي -> مِلِّي, ة + بْ collision, and الليترات French R
    for m in re.finditer(rf"{AB_L}و?مْلِّي{AB_R}", stripped_no_tags):
        warnings.append(
            LintWarning(
                "melli_sukun_trap",
                m.group(0),
                "Use مِلِّي (kasra on مِ); مْلِّي is misread as 'مِن اللِّي' on ElevenLabs v4.",
            )
        )
    for m in re.finditer(rf"[{AR_CHAR}]+ة\s+ب\u0652[{AR_CHAR}]+", stripped_no_tags):
        warnings.append(
            LintWarning(
                "ta_marbuta_ba_sukun_collision",
                m.group(0),
                "Replace ة with soft ه and give ب a kasra (بِ) to prevent intrusive construct 'تَ' (e.g. الخَاصَّه بِتَفَاصِيلْ).",
            )
        )
    for m in re.finditer(rf"{AB_L}و?اللِّ?يـ?تْ?َ?رَ?اتْ?{AB_R}", stripped_no_tags):
        warnings.append(
            LintWarning(
                "litrat_french_r_trap",
                m.group(0),
                "Drop the long ي -> اللِّتَرَاتْ so ElevenLabs v4 uses clean Arabic alveolar ر instead of French uvular خ.",
            )
        )
    for m in re.finditer(rf"{AB_L}و?ف\u0652?ل\u064E?ا(?:ئ\u0650?|ي\u0652?)ح\u064E?ة{AB_R}", stripped_no_tags):
        warnings.append(
            LintWarning(
                "fa_laiha_hamza_clip",
                m.group(0),
                "Separate فْ from لَائِحَة -> فِي لَائِحَة so ElevenLabs v4 never clips the hamza into 'فْليحة'.",
            )
        )

    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VoixExpress v2.2 — Moroccan Darija + French Phonetic Formatter & Linter (ElevenLabs v4)."
    )
    parser.add_argument("input", help="Input UTF-8 script file (or '-' for stdin)")
    parser.add_argument("-o", "--output", help="Write formatted ElevenLabs v4 prompt to UTF-8 file")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a detailed summary of all Darija vocalizations & Darija+French fixes applied",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Lint the input file as-is without modifying it (exits 1 if phonetic traps are found)",
    )
    parser.add_argument("--json", action="store_true", help="Output report/lint diagnostics as JSON")
    args = parser.parse_args()

    if args.input == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.input).read_text(encoding="utf-8")

    if args.check:
        warnings = lint_voixexpress(raw)
        if args.json:
            sys.stdout.buffer.write(
                json.dumps({"ok": len(warnings) == 0, "warnings": [asdict(w) for w in warnings]}, ensure_ascii=False, indent=2).encode("utf-8")
            )
            sys.stdout.buffer.write(b"\n")
        else:
            if not warnings:
                sys.stdout.buffer.write("✅ VoixExpress Phonetic Check PASSED — 0 traps found.\n".encode("utf-8"))
            else:
                sys.stdout.buffer.write(f"⚠️ VoixExpress Phonetic Check found {len(warnings)} issue(s):\n".encode("utf-8"))
                for w in warnings:
                    sys.stdout.buffer.write(f"  - [{w.rule}] {w.excerpt} -> {w.suggestion}\n".encode("utf-8"))
        return 1 if warnings else 0

    formatted, records = normalize_voixexpress(raw)
    warnings = lint_voixexpress(formatted)

    if args.output:
        Path(args.output).write_text(formatted, encoding="utf-8")

    if args.json:
        payload = {
            "output_file": args.output,
            "fixes_count": sum(r.count for r in records),
            "fixes": [asdict(r) for r in records],
            "warnings": [asdict(w) for w in warnings],
            "formatted_prompt": formatted,
        }
        sys.stdout.buffer.write(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
        sys.stdout.buffer.write(b"\n")
        return 0

    if args.output:
        sys.stdout.buffer.write(
            f"✅ Saved VoixExpress v2.2 prompt -> {args.output} ({sum(r.count for r in records)} phonetic fixes applied, {len(warnings)} warnings)\n".encode("utf-8")
        )
    else:
        sys.stdout.buffer.write(formatted.encode("utf-8"))

    if args.report:
        sys.stderr.buffer.write(f"\n--- VoixExpress v2.2 Phonetic Report ({sum(r.count for r in records)} fixes) ---\n".encode("utf-8"))
        for r in records:
            sys.stderr.buffer.write(f"  [{r.category}] '{r.before}' -> '{r.after}' (x{r.count})\n".encode("utf-8"))
        if warnings:
            sys.stderr.buffer.write(f"\n⚠️ Remaining Warnings ({len(warnings)}):\n".encode("utf-8"))
            for w in warnings:
                sys.stderr.buffer.write(f"  [{w.rule}] {w.excerpt}: {w.suggestion}\n".encode("utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
