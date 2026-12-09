"""Sınıf kodları için klinik anlam, Türkçe ad ve risk grubu.

HAM10000 / "skin-cancer" tarzı veri setlerinde klasör veya `dx` değeri kısa kodlardır.
Tanınmayan bir sınıf adı olduğu gibi gösterilir (risk bilgisi 'bilinmiyor' olur).
"""

DISCLAIMER = 'Eğitim amaçlı model çıktısıdır. Tıbbi tanı veya tedavi yerine geçmez.'

# risk: 'malign' = kötü huylu, 'premalign' = kansere dönüşebilir, 'benign' = iyi huylu
CLASS_INFO = {
    'akiec': dict(tr='Aktinik keratoz / Bowen', en='Actinic keratoses / intraepithelial carcinoma',
                  risk='premalign',
                  note='Güneş hasarına bağlı, yüzeyde kalan (in situ) kanser öncesi lezyon.'),
    'bcc': dict(tr='Bazal hücreli karsinom', en='Basal cell carcinoma', risk='malign',
                note='En sık görülen cilt kanseri. Yavaş büyür, nadiren metastaz yapar.'),
    'bkl': dict(tr='Benign keratoz benzeri lezyon', en='Benign keratosis-like lesions', risk='benign',
                note='Seboreik keratoz, solar lentigo ve liken planus benzeri iyi huylu lezyonlar.'),
    'df': dict(tr='Dermatofibrom', en='Dermatofibroma', risk='benign',
               note='Genellikle bacaklarda görülen sert, iyi huylu cilt nodülü.'),
    'mel': dict(tr='Melanom', en='Melanoma', risk='malign',
                note='En tehlikeli cilt kanseri. Erken teşhis edilmezse metastaz yapar; kaçırmak (FN) en pahalı hata.'),
    'nv': dict(tr='Melanositik nevüs (ben)', en='Melanocytic nevi', risk='benign',
               note='Sıradan iyi huylu ben.'),
    'nev': dict(tr='Melanositik nevüs (ben)', en='Nevus', risk='benign', note='Sıradan iyi huylu ben.'),
    'ack': dict(tr='Aktinik keratoz', en='Actinic keratosis', risk='premalign',
                note='Güneş hasarına bağlı kanser öncesi lezyon; tedavi edilmezse SCC\'ye dönüşebilir.'),
    'scc': dict(tr='Skuamöz hücreli karsinom', en='Squamous cell carcinoma', risk='malign',
                note='İkinci en sık cilt kanseri. BCC\'den daha agresiftir, metastaz yapabilir.'),
    'sek': dict(tr='Seboreik keratoz', en='Seborrheic keratosis', risk='benign',
                note='Yaşlılarda sık görülen, iyi huylu, kabuklu/siğil benzeri lezyon.'),
    'vasc': dict(tr='Vasküler lezyon', en='Vascular lesions', risk='benign',
                 note='Anjiyom, anjiyokeratom, piyojenik granülom ve kanama gibi damar kaynaklı lezyonlar.'),
}

RISK_TR = {'malign': 'Kötü huylu', 'premalign': 'Kanser öncesi', 'benign': 'İyi huylu', 'unknown': 'Bilinmiyor'}


def info(code):
    key = str(code).strip().lower()
    return CLASS_INFO.get(key, dict(tr=str(code), en=str(code), risk='unknown', note='Bu sınıf için kayıtlı açıklama yok.'))


def display_name(code):
    data = info(code)
    return code if data['tr'] == str(code) else f'{data["tr"]} ({code})'


def risk_label(code):
    return RISK_TR[info(code)['risk']]