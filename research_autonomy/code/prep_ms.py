"""Training family MetricScenes (huggingface.co/datasets/yx642/MetricScenes, CC BY 4.0, ungated). Steps, each resumable:
  python prep_ms.py pick  <raw dir>                    file list and all meta.json from a blob-filtered git clone -> pick.json: per folder an order of frames, first five spread in viewpoint (photos) or time (video)
  python prep_ms.py get   <raw dir> <out dir> [max folders per part]   image.jpg + depth_partial.png of up to 5 good frames a folder -> npz, one .idx a folder, fail.jsonl
  python prep_ms.py match <raw dir> <out dir>          (GPU) SIFT between all frames of different folders + fundamental-matrix check -> pairs.jsonl, the evidence for merging folders into sites
  python prep_ms.py index <raw dir> <out dir>          sites = same landmark name, hand lists, matched folders, and look-alike folders if place.jsonl is there -> index.jsonl
  python prep_ms.py place <raw dir> <out dir>          (GPU) look-alike folders by MoGe-2 encoder features of the index frames -> place.jsonl; then run index again
  python prep_ms.py check <raw dir> <out dir>          <raw>/check/index.jsonl, 300 frames for predict.py moge2
  python prep_ms.py scale <raw dir> <out dir>          from the matches: do separate reconstructions of one place agree on size?
  python prep_ms.py within <raw dir> <out dir>         the same between frames of one folder -> within.jsonl
  python prep_ms.py conv  <raw dir> <out dir> <moge2 maps dir>   is raw depth z or ray? two-view agreement, flat patches, and slope against MoGe-2
Depth PNG: 16 bit, 0 = unknown, 65535 = infinite, else ln d = ln near + (v-1)/65533 ln(far/near), times `unit` if the header has it. K in meta.json is divided by image size. Out npz: rgb long side <= 1024, depth long side <= 512 (nearest), K for the rgb."""
import collections
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

URL = 'https://huggingface.co/datasets/yx642/MetricScenes'
SIDE, DSIDE, N, TRY = 1024, 512, 5, 12
SRC = {'AerialMegaDepth': 'amd', 'MegaScenes': 'ms', 'Stereo4D': 's4d'}
DROP = {'Grossmünster_0'}
FOV = {'amd': (5, 120), 'ms': (5, 120), 's4d': (45, 75)}      # degrees, horizontal; outside = a failed focal estimate
# AerialMegaDepth folders carry only a MegaDepth number; names given by eye from 4 photos of each, spelled as in MegaScenes where the place is there too
MD = {'0000': 'Palais_de_Chaillot', '0001': "Nelson's_Column", '0002': 'Big_Ben', '0003': 'Big_Ben', '0026': 'Big_Ben', '0080': 'Westminster_Abbey', '0004': 'Notre-Dame_de_Paris', '0005': 'Louvre', '0007': 'Colosseum', '0008': 'Piazza_San_Marco', '0011': 'Empire_State_Building', '0012': 'Arc_de_Triomphe', '0013': 'Sacré-Coeur',
      '0015': "St._Peter's_Square", '0016': 'Piccadilly_Circus', '0017': 'Buckingham_Palace', '0019': 'Sagrada_Família', '0022': 'Brandenburg_Gate', '0430': 'Brandenburg_Gate', '0048': 'Reichstag', '0023': 'Pantheon_(Rome)', '0024': 'British_Museum', '0025': 'Tower_of_London', '0027': 'Ponte_di_Rialto', '0032': 'Duomo_(Florence)',
      '0033': 'Centre_Pompidou', '0034': 'Pike_Place_Market', '0035': 'Old_Town_Square_(Prague)', '0036': 'Trevi_Fountain', '0037': 'Alcatraz', '0041': 'Ponte_Vecchio', '0042': 'Palazzo_Vecchio', '0043': 'Statue_of_Liberty', '0044': 'Paris_Las_Vegas', '0047': 'Lower_Manhattan', '0049': 'Place_de_la_Concorde', '0050': "St._Paul's_(London)",
      '0056': 'Vittoriano', '0057': 'Piazza_Navona', '0058': 'Spanish_Steps', '0060': 'Flatiron_Building', '0061': 'Grand_Place_(Brussels)', '0062': "Castel_Sant'Angelo", '0063': 'Duomo_(Milan)', '0064': 'Ferry_Building', '0065': 'Neues_Rathaus_(München)', '0067': 'Wrigley_Building', '0070': 'New_York-New_York_(Las_Vegas)', '0443': 'MGM_Grand',
      '0071': 'Charles_Bridge', '0098': 'Prague_Castle', '0076': 'New_York_Stock_Exchange', '0078': 'United_States_Capitol', '0083': 'Parthenon', '0086': 'Pont_Alexandre_III', '0455': 'Petit_Palais', '0087': 'Lombard_Street', '0090': 'Royal_Palace_of_Amsterdam', '0094': "Chinese_Theatre_(Hollywood)", '0095': 'Casa_Milà', '0141': 'Casa_Batlló',
      '0099': 'Jackson_Square_(New_Orleans)', '0100': 'Roman_Forum', '0122': 'Roman_Forum', '0101': 'Hoover_Dam', '0102': 'Washington_Square', '0103': 'Chicago_skyline', '0143': 'Chicago_skyline', '0104': 'Stephansdom', '0105': 'CN_Tower', '0115': 'Piazza_del_Campo_(Siena)', '0117': 'Piazza_del_Popolo', '0121': 'Venetian_(Las_Vegas)',
      '0129': 'Institut_de_France', '0130': 'Cologne_Cathedral', '0137': 'Seville_Cathedral', '0147': 'Albert_Memorial', '0148': 'Berlin_Cathedral', '0149': 'Hôtel_de_Ville_(Paris)', '0151': 'Palace_of_Fine_Arts', '0156': 'Saint_Mary_Basilica_in_Kraków', '0160': 'Edinburgh_Castle', '0162': "St_Giles'_Cathedral", '0175': 'Place_de_la_Bastille',
      '0177': 'Granada_from_the_Alhambra', '0181': 'Palacio_de_Cibeles', '0183': 'Stonehenge', '0185': 'Helsinki_Cathedral', '0189': 'Mont-Saint-Michel', '0190': 'San_Francisco_City_Hall', '0197': 'Praça_do_Comércio', '0200': 'Panthéon_(Paris)', '0205': 'Luxembourg_Palace', '0217': 'Trinity_Church_(Boston)', '0224': 'Belfry_of_Brugge',
      '0231': 'Moulin_Rouge', '0235': 'Leaning_Tower_(Pisa)', '0240': 'Alamo', '0243': 'Independence_Hall', '0252': 'Parliament_Hill_(Ottawa)', '0257': 'York_Minster', '0258': 'Gendarmenmarkt', '0271': 'Royal_Exchange_(London)', '0281': 'Horse_Guards', '0285': 'Victoria_and_Albert_Museum', '0286': 'Royal_Palace_(Madrid)',
      '0290': 'Old_State_House_(Boston)', '0294': 'Place_des_Vosges', '0299': 'Santiago_de_Compostela_Cathedral', '0306': 'Wenceslas_Square', '0307': 'Plaza_de_España_(Seville)', '0312': 'Invalides', '0326': 'Belém_Tower', '0327': 'Frauenkirche_(Dresden)', '0331': 'Alamo_Square', '0335': 'National_Archives_(Washington)', '0341': 'Santa_Croce_(Florence)',
      '0348': 'Philadelphia_City_Hall', '0360': 'Hofburg_(Vienna)', '0366': 'Space_Needle', '0377': "Heroes'_Square_(Budapest)", '0389': 'Rozenhoedkaai_(Brugge)', '0407': 'Puerta_de_Alcalá', '0411': 'Wellington_Arch', '0412': 'Philadelphia_Museum_of_Art', '0446': 'Parliament_Buildings_(Victoria)', '0472': 'Grote_Markt_(Antwerp)',
      '0476': 'Westerkerk', '0482': 'Adler_Planetarium', '0493': 'Christ_Church_Cathedral_(Dublin)', '0496': 'Arc_de_Triomf_(Barcelona)', '0860': 'Tokyo_from_Tokyo_Tower', '1017': 'Grand_Canyon', '1589': 'Mount_Rushmore'}
# Hand list: adjoining landmarks (roughly within 300 m), parts of one complex, places that show in each other's photos, one skyline seen from two towers, or landmarks that one walking video passes (centre of Rome, Venice, Las Vegas Strip)
NEAR = [['Acropolis_of_Athens', 'Parthenon', 'Agioi_Apostoloi_(Athens)'], ['Teatro_Olimpico_(Vicenza)', 'Palazzo_Chiericati_(Vicenza)'], ['Sé_Velha_de_Coimbra', 'Sé_Nova_de_Coimbra'], ['Bank_of_China_Tower', 'Hang_Seng_Bank_New_Headquarters_Building'],
        ['Opéra_Garnier', 'Olympia_(Paris)'], ['Trevi_Fountain', 'Galleria_Alberto_Sordi_(Rome)'], ['Leaning_Tower_(Pisa)', 'Cathedral_(Pisa)'], ['Dam_Square', 'Nationaal_Monument_(Amsterdam)', 'Royal_Palace_of_Amsterdam'], ['Długi_Targ_Square_in_Gdańsk', 'Gdańsk_Main_Town_Hall'],
        ['Old_Town_Square_(Prague)', 'Old_Town_Hall_(Prague)'], ['Piazza_De_Ferrari_(Genoa)', 'Fountain_in_Piazza_De_Ferrari_(Genoa)', 'Teatro_Carlo_Felice_(Genoa)'], ['Fontana_del_Nettuno_(Bologna)', 'San_Petronio_(Bologna)'],
        ['Dresden_Castle', "Brühl's_Terrace", 'Kunstakademie_(Dresden)', 'Frauenkirche_(Dresden)'], ['Mosque-Cathedral_of_Córdoba', 'Palacio_Episcopal_de_Córdoba'], ['Luxembourg_Palace', "Théâtre_de_l'Odéon"],
        ['Royal_Palace_(Naples)', 'Galleria_Umberto_I_(Naples)'], ['Branicki_Palace_in_Białystok', 'Rynek_Kościuszki_in_Białystok'], ['Big_Ben', 'Westminster_Abbey'], ['Piazza_San_Marco', 'Bridge_of_Sighs_(Venice)', 'Basilica_di_San_Giorgio_Maggiore_(Venice)', 'Ponte_di_Rialto', "Ponte_dell'Accademia_(Venice)"],
        ['Empire_State_Building', 'Radio_City_Music_Hall'], ['Brandenburg_Gate', 'Reichstag'], ['Duomo_(Florence)', 'Palazzo_Medici-Riccardi', 'Palazzo_Vecchio', 'Ponte_Vecchio', 'Santa_Croce_(Florence)'], ['Prague_Castle', 'Charles_Bridge', 'Church_of_Saint_Nicholas_in_Malá_Strana'],
        ['Venetian_(Las_Vegas)', 'New_York-New_York_(Las_Vegas)', 'MGM_Grand', 'Paris_Las_Vegas'], ['Pont_Alexandre_III', 'Petit_Palais'], ['Colosseum', 'Roman_Forum', 'Vittoriano', 'Pantheon_(Rome)', 'Spanish_Steps', 'Piazza_del_Popolo', 'Trevi_Fountain', 'Piazza_Navona'], ['Peter_&_Paul_Fortress', 'Saint_Peter_&_Paul_Cathedral'], ['Duomo_(Milan)', 'Galleria_Vittorio_Emanuele_II_(Milan)'], ['Chicago_skyline', 'Wrigley_Building'], ['Pont_Neuf', 'Institut_de_France'],
        ['Cologne_Cathedral', 'Hohenzollernbrücke'], ['Royal_Albert_Hall', 'Albert_Memorial'], ['Granada_from_the_Alhambra', 'Plaza_de_las_Pasiegas'], ['Banco_de_España_headquarters', 'Palacio_de_Cibeles'], ['Boston_City_Hall', 'Old_State_House_(Boston)'],
        ['Belfry_of_Brugge', 'Rozenhoedkaai_(Brugge)', 'Sint-Salvatorskathedraal_(Brugge)']]
# Videos (YouTube ids) that show a photo landmark or each other's place, found by eye on contact sheets of all 1,391 video-only sites. A key that is a photo landmark joins it; the others only label the group. Where places could not
# be told apart safely (Khmer temples, one walker's woods, the bands) all are joined: a wrong join only makes a site larger, a missed one leaks a held-out place into training
SEEN = {
    'Colosseum': ('3q6evYCab2o 4R3fOmAmFzE 7YAIbIXy67Y 9JFvu89iRIw 9whP2cpK3h8 C8FDo1lzAg8 NaMsTfmDfkk Wrlcqekkqts Zoa3ijWvhgA _qULY3Nsydc cW82aLVifuc i2tP7otEK9A qIMqXYqwKfM qN047DxRJkY wrWCRpGr1Vo y1e-TwNNiiQ 1MojZ7SAgDU 991zpfTyBiA K86jkBjpIzg '
        'VrtOCXZkEd0 0_rPtBGOXqM 22yPHYkzcds CMwZrkhQ0ck YVidq0HFQmA so6fzrhKigQ 2L_xcykW0Ns 8_PtTdONowU fjjT_Vtj69I rC_XLYlbz5I xPE0kmx3XS0 1dAFDjB2dOw jNSGSqLHItY 2ifBtuqrv-Y MTBj6EupXKg'),
    "St._Peter's_Square": '0VK5ZtK01jY 9iT4EJc5FAw BDGFzvOkNRw L5j711Qxvl8 SAsRDn6iCGY XfiX-pUsiTE a4HFj0yCElE anSSBQtI-04 mzXuaZxQ8UY s3Ou1l_GKL0 sSTu-s7W0Zo',
    "Castel_Sant'Angelo": 'J-ZHBa8kRFQ',
    'Piazza_San_Marco': ('-S0kWuBlCWQ 4wTa_v8sjnM 50DduykmsoU 5XfvphNT9rM 8CdyJVzkmac 94YoY-4AoSo 9VYtG4Ipq0M BXCjUGcEg0g CH429fX8Tpk EEyKRYVzrbc Fru632Ff0cE JNPfON6PxH0 JRkFF1jksp0 MDRVOfUOTow Qx_R5cBkQGM TO1GPDyxJA0 TOUJHGJ4qNE U2JZeSCJSus W9-rascx3-Q '
        '_pj4VogaG_E cXdt3GxI40E e5wFy9c194Q fCXFHAc0qNU iUTLGxL1FG0 iajDnQBPLJk jhSXWmjk5N4 lYmdtYhyLAg m1OTZ7gzZ7M mtJ3cv5eTFA pE3KK3zgfjI pQo8__LCGHE qRk4g4ZxtX8 r8uC7MypAts rXeJ3tbfPFI rag03Xn-TVw sEmtarVAXwE x98rJpH0vMc zQGrrvW1WHM'),
    'Acropolis_of_Athens': '2il14PLzQGY 9KXRX61VzFs EZhf5FTJwJ8 GUsCLjq1bbw PXbEsCqUJS8 QEtdvkfV_Nk Wo9fq5Z-8q4 d5IQUmnhIyU hBEYzVpoLvU qJ8UKiQY5P0',
    'Red_Square': '6NzFWPIdNp4 7lUW8ziLIvw 9AEW5NEVYs8 EmYrA-VSShY FjZu__kmGQk NkiDaTarcXw dRIIoFqsftU gmuzjp6wnbA om1YhhLmUkE',
    'Peter_&_Paul_Fortress': '-3Sx43OYGJ8 CFpuATNczJI Ky_KXx7OBv4 aKrbw_HOntA',
    'Grand_Peterhof_Palace': '4qzkx6tCwJo jpspc0bQ5Cc',
    'Building_of_the_General_Staff': 'IedfdBjKci4 NTceijQhlTk v3uNFk93gVw ZgNYSlZdBoQ b5oJfn8vWWk MtrgBdci-5E GGJwuxDQWuw 1AVdHFFPTYE',
    'Angkor_Wat': ('1MdRFd29bGI 2TArD2UsBlg 3QwhwbASZp4 5yuSe9tE9aI 6SvBi7pugl4 6x1tJmt3MhY 9Qsl81tmdvs ADXfrqcOtrA CDZtPAtci4k Ebl7P16puNQ F0Rdy0gKsGE FI_drMOKU4o HFcTGOUo2io O3tNeGAcN5w P5hsCcX8HMI Qow2YIDKAHc WVa-dNhOESQ Xph4-qvaqjI Yp9bHudLPLk '
        'ZLoM5opxkr4 _Eyt2Cb6XiI eXYAHCVKx_0 eimSXqXK558 fhiMO8L3yXc hKVEMzgo1z4 i2BAa_J9Lzs l6aGH1qAXuE m-xROAb-9bY mGo7ihC6nlc mNsAi-ZMzi4 mOYYOk5QBg0 oSQuCAhAefY p6gB_QpqDdY plZrgWSvNio qkoVGNDeBbI vZxuhDkfoXc z9uTAjY_GXw zLEtFngVCOk '
        '6ctW0Ae-52k'),
    'Venetian_(Las_Vegas)': '5iKlPbfXz20 8airEbcE8lc FVSnnjMp0kw HOhhAqO0GHk jfmsbsTsHt4 toyQeO8p5OY vbtvoC-ht0M waCJpFCHl4g Sg8tJnbSnxI dOdJb1buEs4',
    'Hoover_Dam': 'V7LwsAcuoCw',
    'Chinese_Theatre_(Hollywood)': 'UwzcOFMJnyI',
    'Bank_of_China_Tower': 'NVa4Z51FmaQ',
    'Delphi': 'XqlihioB7Wo Bv3LKGwlW0U npCcI5-SXzg ipjzOAGgvcU',
    'Sofia, Nevsky cathedral': 'yRM1a77iwC0 4zmtZ_IS9JA OewWSbp3T2c',
    'St Petersburg, Nevsky monastery': 'Vqn2fLXQEYs eGmEHJFJ3Bc',
    'one church': 'KKDBJA0p9zA T2mrq1W--zE',
    'Istanbul, Sultanahmet and cistern': '7CqhO5FVHfc H2J_sw2orcg f3uwk5aBil4 nKtszsNXMdY skDSc26LvPc 4pTGQiKSJSk n8HO3IL-s4c l9bC-91AuSw MUtwF9wUM9U gbBvDbLz4Zg bl5RatTP-bA 55o4gbaItNY',
    'Istanbul, Grand Bazaar': 'E2JLcXcYZGY Ll05RoogkDU SRXBxadKyJo izAlNZmwGXU muc0oS2sTvU',
    'Belgrade, Knez Mihailova': 'E5KD24pPvLI GXndm2qk_CY Iu0ClajgzvI',
    'Saigon centre': 'J3mrhe0yZE0 Kh42LoZOS2Y MBqXEKwVjKE oEP8p8cnVQM oGc9xXbXYvw KneOGB8D3D0 _CEOC1WG83c gr1ZrF-3k_4 kB3i-970_K0',
    'Phnom Penh, monuments': 'Apejggqz6bg jvuy1Mh7d8s lFw081jzNR4 5vz03DU_YYQ xRRAgBxDkcM',
    'Bath Abbey': 'LQhfi_X-L6Y MAq5TdIRHqM',
    'Salisbury': 'X658_o4K7QY kHsCmGznTF8',
    'one hall': 'KA8vgnXn0Jc S8AhmrpZk-8',
    'Istanbul airport': '36vrgXIFWU8 9pWtS2CfDhM KBwDAcCPWew LT4S94NBN70 hOBqI_6pWRU',
    'Singapore, garden domes': '3VDtiWBLdMY 9R6BIhH0kuM E6AoViKlkWc QvtdGMpEg24 UJ8gPrslATY a_wQtm4WMHA may4DnNwXhg tcL6dc1hbFE tewgWw5awGY xhqQy6sA_vA',
    'air museum and air shows': ('-8QlKmdw77E 32AsImp6kfM 4_CEqPIrors 4sGKdvl4zqI 5BmOsZzqmrY HNZGQrmN3Lk IDbMZONnNMs IxC6Ii3D85s KRUvYxHb3rE MKE8fK7-_kw MPZV54EIJMg N2TJQ6aOAE4 PJVsCJn0YqQ QmWt_vL5DoA QoaSWk3HFOg Rv7ihDuwyx8 UdNa-tsNz7M VX1YRKEmiQE YXkzw5HBLaw '
        'Yuq3fYLjpxM aES3x9rkdjQ e-TSAZ13oGM fYxGGCcpMe0 fbJLLGhTbPo m1btbb2DO0g oJxidia7KZU oj1oHxlJzso pQGx5JWvOo0 pfjG3I87sfg qYiNAd34XkU rWIDoFj1IHQ rkiAwYGvkfU ruDPj2yGiSA uiX-xGR8ja4 xLinXjg4hSo 6lqkp6LkUFU crFgM9Z0HhQ QvgFvQTnWtM '
        'f_jd2TQekIk fvwoKdZ3zPY s6FAacAhhDQ 47CAcP6USus S-HO0B2ivX4 -XMsZyLFMvw AvEA_MEQs_I 9A5GmnAh80M bMYCoQ3DIZk'),
    'one conference': 'SqT6pfQiXko dE1UYUqcrss qW8o0UyGnF0',
    'band rooms of one group': ('ES9BRaK1zLQ -XlKQHfYHIU 0lDkTQFrBro 2uHZBPY0Oq8 3h5B5Pv_nQg 5dlROHKEvAo 5m1zwUfsrIE 5o1GEpdU5G8 ARhUj8UKCJE AdRB6_0h6eE BYVELfqsqpc DbzVwSq0PCQ EB1xLiAeyRs FT0siHQzCOA Gkedlx3Xf40 HpSMgxMPSPU I8K4k1W1Vfc IEcBMfHKg8M Ij-EG_NS7Uc JX62_ceTKBI '
        'Kk2xXDuzV_Q RAiIVcClves TblYOjoKdME VpXLi9yJCkI WruvK_CuGDs Xi-Ewa0saSc ZmmjBxz_Klc e3MnmsGjUAw fErGXroswjU h8dXL_k0jRY hYi1nClVfjM ioLdd6sYSws jMMvgaDZNR4 kxgMFLYeDbI m-N2rI-qZ58 3iPH2JMkppk fvqLAXuzqhg 2rn9F8mq-d4 tj1kL9RgV9g '
        '07uWNtc_-8Y'),
    'puppies': 'kJuYvFuroKM m2QwFvrIURU plUBFDfqkUs',
    'Marina Bay Sands': '28HAVjJK6uo CPv1XxmTi9A GnznwewL380 OOuZzK5sZfU RwEFgWLobwg VmLPazCdAxQ xZtdiIVlEUs',
    'one beach hotel': '9N855QNB7Oo 9ZoqxDC4Q7A EgK2lWha94A oFjhQfZAC-Q',
    'Lima, adobe ruin': 'FRrKBxghzZk Ug5ATB7N_C0 m18r8tBLA-I xiiCUubzxhI',
    'Phnom Penh, pagodas': '2uD0oftkrGU 32jatxR78_E 49J2il7z6Mg 5eTHXTbMXiY CcR_AX4Cwxo Drxn8SR9ZHU HfMq7Q9g4TU Z6mdioPDgIM kKSEywnE3zM sX4MofA8RHg uLU1XzOYkr4',
    'Singapore, Thian Hock Keng': 'jrrvWHKtkb0 pYy5IJFXVFE',
    'Cusco and Machu Picchu': '0Q1x6H_GY9I 4B32ELh7vS0 73U68qgmnb4 IJQ-_EO8ix8 N-2eg75ymAQ SQu02vW_oeE ZejEc8GCnoE aCUycGDSafA cK9509V4YvI dM_-HJRrBas sWI1W4gnAnk wM5Mrai1oh4 yeE97juoHgM',
    'dolphin lagoon': '5LCvj2zGbuE ivKIgrkrl_M',
    'one zoo': '8gaJZU61psE L-5Ur-g0Q9s',
    'Istanbul, Istiklal': '3jz-MBQwN3Y GL2THkzr0WE a7aQ6v9y8eg o236zgYy-Hk',
    'Brasov': 'GTjdBtCWBQs YIpsDX1TKOs lZbkmzcai9g',
    'Melbourne': ('-V1TK-oVUZI -hytLpZm0OU 6BtYpOk2oOc 6Ip-FY7Frso 83CwJAQXWYg I95Ab5j3CdQ Jjd1YIgwCBM Qojf2-xEBm0 Qwurlw3dmPw S3oz48fP4DQ Xox7egToNmU a_gdpE0AJRQ cnDzS8PBkiQ gy1HsLcWqvg h8uqVl4FXlc kWTjwyA7cyg znPs0mF9dbQ doEVhmc0VWI mOzE4IaxJAU '
        'paYWPP8kjdI OhYfzo-0E-E S7uqLWRdM4o McjaFLnTAns 0YZlmHL3GWk kaG0xDw76gc tRXV4JiU5w4 3eTe07SbI_Y YcrijbxHdoQ dZy-L8kF3Ig COZ7RPJXU3E AiIhxL5o9WQ mBI_TYEef7U kZVNml3jPBw'),
    'Brisbane river': 'MyfVYIf7Quw QpZUsmd0UrU vXhyl1YSzLk',
    'Buenos Aires, Puerto Madero': '40vEvtMOGjk QgGDtjBzXYA k9RsiBRpyGo',
    'Disney parks and one night fair': 'SlmI90iiv_U oxauerulYUo 4B-FPa9msl0 5b_PrKFfxfo _CWVtEj3RHA reDutdFNpXk x6g8GAM7vVw',
    'canoe lake': '05exsCH-v7U 0E3J3etQQIY GM-YQ94zn-w I3xAfiNCI54 LUjPCtOKFvY O0Dk-ZhSNiE SxupUv0D7Dk Y7xnx59d3jo _hSXkR2e0ww agmn-fxi-eU dtULTQlYCN8 jGpMA1061wY kpSx2MZXI0M',
    'Le Mans woods and Atlantic coast, one walker': ('tgH40PPkcuQ -Zq4I939Md8 -yyNem7Qjn4 13hUz0WnAK4 629gwa8vzX0 7B2LzgxRWjM 7P5MEQEfZm8 7PhP_3ueb5U 7aX_gaS5YuU 87zJp4B-mtA 8Phgu1gBn90 9KXDP2uX0UM 9V5hEv8VT_A AV-zS--Y5z0 B_ma9mEX3KU DUHoUVTX284 DgUsvS9k9FA HbPegU-RWKU K6AQ9r9sd7M MGIhC_mJ1n4 '
        'MkcLIo3dxWw Nc0RTrWBaXs Nwzi4V-HZoU QUIlzbQsULo QdqS1Z0LJCo SF55dSXKKs8 TQCvDU0ho_8 UG7E5stiEK8 WiMRtIKvUWI YKwMMWUB6bI _8ebXnKNs54 dn-ASjSXfRM doG_3Hg-P7Y egQ5r8re_Aw gVbEkd_79Fk gstK1XDFTwg hIbmoQFCkoo iWDdth3BR8Q itxQm6bbvF0 '
        'kRFnGn2ixqY kkamBv_xV3I m1O22YYaNVs oC5fjCU2AcM paLwTbVLpoY s72dyj-_Ir0 sRiVLyX7XpY tYB7LdYt3sw tolF4Q3SCUM u3UgsriWI24 uMRWIr9x75U uNOj-Zvq-u0 vePAKl1P5jk wRhPUGupTfw zYRH5JAgAvk zoRJxA0cLvE -RQmczpFM5I -mrggAxvgBY 08QWu9Nka14 '
        '0ZbipODifVw 12GxmVj_ZUI 1d1FCHLG-ig 26oKN-sW-H0 2eozVe23VOE 2xqr1_ZWrl4 4O-6JU5JJjk 4bNi1DrLrr8 5NcX1QonjmQ 5TZkIqZqEqU 5WMWevFTgzg 6AT61-ywSMQ 7dx1YuLptqY 7e0QJkwiGD0 83s6xHZLSV4 8Zk8nOk-abM 9-jx8LWn7lU 90B4mZMs7vM 9FXYGc3vEa4 '
        'Abm8-nd0DTk AiEgvF5dZ2s BNHPmDvj0K4 BO8qv-nkU0k BtO0fVxDxYA D2f9nkDdbtw E5j5u_n9zSg FSj0J-lTUSo F_ss3KT23bA FkstoKIkjtI GHOxXJBfCe8 GfOsULyu564 GlcZhAV3k0k Gt_nkNYlsd0 Gw9bJKY1lA0 HNgUxN4xZEc HOdskCcIMqc HXjhYTdN05E HjBd4D-BfXc '
        'IizsY-DyekY J1vbghqFaMY JS0PloawMjY J_xB-ObUpwg JpCe5M_UpCg KOLtZiADDfM KeBt8cyxao8 LLYRe-R4K-A LbVs08vTu1o LmLSFAInlTk M9o7LVb_lWo MtyAqnOBPfo NDlECKN4_kY NPTyL_ZKgSQ OCwi_HE-MeQ ODMFywloyxQ OT-Vr33-hKM PBZ_siQvS6Q PMTKUDP62LI '
        'QFW2B0IazHw QSmcIKB6cQE QfoD5dqv1bM RoEyvW0_H9E RskwgEVE7lk S_ykp9FUF_o SbSPTMohhrU SmGJxxJSd_8 T31qfIzYEog T9IVc7ev8IM UgTbz9zVF4w UyZbxDM76kE VGpCzdkRStE Xm59ozqsBzM XsLeQXy07oY YLRHk6IL_j4 Ydu2HWr45Mc Zoh5Ufv1s-E ZxRtEd-7H3w '
        '_S_xOlid9us _czhl5zFPHo bdDdmq5W-3o dFesNcZv7zk eF95zokViSE fd_Kt7AgEB4 g6Xkki_Gt_Q hWZfzbiBKII i9p9FCFd7Xk ix8NQcTSyzI jXs2X4tdGpE jaPnT7ef69s ksugBlgFxcQ laN4ceQhsNA m9w9qmfx1zM mowZoIT7r6A oWOjmtiDqxc oXTDDwZLjcc p3cxEdPgcgg '
        'pB4GRfAKtbs pD869BKDhhI pd-7VuWyoj0 pvnzIFVX1hk qNaur_be_QM qf9pFD7Cq5I qqYxvlV_894 rIGHKJmjDa8 s3geiFETkeg s4eoWQk5Pjo tM2xaF8onTY tNiPNLbBBWo tsA3PEUKBJU uM7OsbCjqFs uZefNhg2iuo uf8_D9S2mT4 wVj5djk11bA wYm9TDesIPw wlppL1pu1IU '
        'x6z6QL9mJWE xeGEz1qkbao xesKIFi3rPU xf7LUvvtXOc z6hBNJxhot4 zN48PpOgPDg znRDlMEu08M UvdB79CrNHg'),
    'Japan, one valley': ('-MIyhI0Wgoo 0dBwfeDJ-Dg 2nWsJ2TElWY 3I-5dYXLgck 3lI7Qb5E5qM 6wE6ozkqz_8 8Ops9-LeV2Y By73PtdY9lk Ewhdcl1SJyM I_jzfddZt3Q JMczeJPqk3U NHZ5ECN3wQ4 QD8cDq3rMDU QG3bcOZG-UY RLK2hGcCXn4 RvQzLUjSVBE T992OrK9kH8 TmnmacASKNU U7xg221Qc9E '
        'UmkR2tYLBko Vgr1NW3WgaE WJeHhRii6JA Xe3hmWN3Qp8 YHlpGkt3b9k aCMPLClBK1M c1q2qbLKte4 cGyYLMjEfrA eBdGVSUmR68 gOIcwHSZiQw gq2AIoNMaJg hFXfYEb4Agk l8-_sK_FCzw ltQokoLOTpI p800I0WhqkA pUWOGcxRL-k rNRhdBqXNXg rWOHWdi8Wo4 tTlVc7QSD3c '
        'u1sm81CwjAQ vUEPzV3ai5c yNSRIGY4O8A ycV8gBYMOT8 z6D7gtiXv_Y zbq5QZ8_YOY'),
    'one ski hill': '3rl9-hwJ0iI 4qVmP5JDa7U OxhRcoCq15Y rfijppkyEKI',
    'Asakusa': '-r3jv-uXmw0 LuV05LVZlnM',
    'one water garden': 'HLbIkmONnes dY9yMAU9-dg',
    'one bonfire': 'LEwr-rVdhWc pO9O4HnoiqM',
    'Tokyo streets': ('170slJgXdos 8z501XLjXUI Eedaq6GbOag -oLcmfK_hFY 0JBKLg6LXOM 1HQA2D4X5mk 48JCr_RmoIU 4ty7owV1HPA 5H9F5g7wIrY 7u9i5VKYVLk BU7RtLhrggs O1lraa7pP3Y PcfUEnSAN2Q SgUynFJEjxY TAJ-0EeE52A Tk7GSJpmp98 Y33jH9qWoto bYcph71YPqw eYkEeMVH4B0 '
        'hzwyULSwGQY oxfMvwb7cGs qXX2hkRnwm0 s2XL7aJexjI NCLKVSkUKXM'),
    'Singapore, Saigon and Siem Reap streets': '4SDseGKnMSM dDxrd0-OWmI jPtNpKsuF-A XYdAeOsCyCM hlEvUhCOC2E Kwsm_xqfD2w 0Zvb3zGw4Nw 0cyZij1kxiM eGzT8DKX2hU wCowuGN3_-w mQeGaN_Nq7E',
    'one forest road': '3WdavAssjUU 3bvyQcInbSo',
    'one lookout': 'jWp05k2arjw MR36M246aSc',
    'one night market': '0R8X8AjLAnY eXPbJ7IpMec',
    'one table': 'EfCaa4SiZyE gnFcZKxJlnU',
    'one stove': '7sj4ykkO0sk FyK-R74Jwi8',
    'one grove of giant trees': 'IPI97lZptjo 92_p076bcnQ',
    'one reef tank': 'Lqhj6rCE6E0 McdMXjzLEx0 cQRujvVHbJw TrX0cYKRr9Q',
    'one wizard village': '-9SUMp35t30 aBalllVXv8E'}
ALIKE = (.85, .9)                  # cosine above which two folders count as one place: last-block class token, and mean + class token of blocks 17 and 23 together
# Matches of 18 or more points that are wrong (street-sign lettering, railings), out of all links between differently named landmarks
SKIP = [{'amd_0037', 'ms_078'}, {'amd_0037', 'ms_079'}, {'ms_198', 's4d_JS0PloawMjY'}]
ROLL = {'ms_177': -90}             # most source photos of this folder lie on their side, so the up direction found from the cameras is a quarter turn off (seen by eye)


def rot(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def order_photo(M):
    """Five k-means centres over position, view direction and focal; nearest frame to each centre first, then the next nearest of each centre in turn."""
    fr = sorted(M); R = np.stack([rot(M[f]['quaternion']) for f in fr]); t = np.array([M[f]['translation'] for f in fr]); C = -np.einsum('nji,nj->ni', R, t); fx = np.array([M[f]['intrinsics'][0][0] for f in fr])
    c = C-np.median(C, 0); s = np.median(np.linalg.norm(c, axis=1))+1e-9; X = np.concatenate([np.clip(c/s, -3, 3), R[:, 2]*1.5, np.log(np.maximum(fx, 1e-3))[:, None]], 1); ok = np.abs(X[:, -1]) < 3
    # up: the camera x axes lie near the ground plane, so up is the direction they vary least in; sign from the image y axes
    # (when all cameras face one way that is ill-defined: fall back on the median image-up direction)
    m = -np.median(R[:, 1], 0); m /= np.linalg.norm(m); u = np.linalg.svd(R[:, 0], full_matrices=False)[2][-1]; u = u*np.sign(u @ m) if abs(u @ m) > np.cos(np.radians(25)) else m
    roll = np.degrees(np.arctan2(R[:, 0] @ u, -(R[:, 1] @ u))) if len(fr) >= 5 else np.full(len(fr), np.nan)
    I = np.where(ok)[0]; I = I if len(I) else np.arange(len(fr)); k = min(N, len(I)); Y = X[I]; ce = [Y[np.argmin(np.linalg.norm(Y-np.median(Y, 0), axis=1))]]
    for _ in range(k-1):
        ce.append(Y[np.argmax(np.min([np.linalg.norm(Y-q, axis=1) for q in ce], 0))])
    ce = np.array(ce)
    for _ in range(30):
        a = np.argmin(np.linalg.norm(Y[:, None]-ce[None], axis=2), 1); ce = np.array([Y[a == j].mean(0) if (a == j).any() else ce[j] for j in range(k)])
    D = np.linalg.norm(Y[:, None]-ce[None], axis=2); a = D.argmin(1); L = [list(np.where(a == j)[0][np.argsort(D[a == j, j])]) for j in range(k)]; o = []
    while any(L):
        o += [L[j].pop(0) for j in range(k) if L[j]]
    o.sort(key=lambda i: bool(abs(roll[I[i]]-90*np.round(roll[I[i]]/90)) > 20))      # tilted shots last; quarter turns are undone later
    return [(fr[I[i]], None if np.isnan(roll[I[i]]) else round(float(roll[I[i]]), 1)) for i in o]


def order_video(fr):
    fr = sorted(fr, key=lambda f: int(re.match(r'-?\d+', f).group(0))); n = len(fr); o = [int(i) for i in sorted(set(np.linspace(0, n-1, min(N, n)).round().astype(int)))]
    while len(o) < min(n, 4*TRY):
        o.append(max((i for i in range(n) if i not in o), key=lambda i: min(abs(i-j) for j in o)))
    return [(fr[i], None) for i in o]


def pick(raw):
    if not os.path.exists(f'{raw}/meta.git'):
        subprocess.run(['git', 'clone', '--no-checkout', '--depth', '1', '--filter=blob:limit=2k', URL, f'{raw}/meta.git'], check=True, env=dict(os.environ, GIT_LFS_SKIP_SMUDGE='1', GIT_TERMINAL_PROMPT='0'))
    if not os.path.exists(f'{raw}/meta.json'):
        T = [x.split('\t') for x in subprocess.run(['git', '-C', f'{raw}/meta.git', '-c', 'core.quotePath=false', 'ls-tree', '-r', 'HEAD'], check=True, capture_output=True, text=True).stdout.splitlines() if x.endswith('meta.json')]
        b = subprocess.run(['git', '-C', f'{raw}/meta.git', 'cat-file', '--batch'], input='\n'.join(a.split()[2] for a, _ in T).encode()+b'\n', check=True, capture_output=True).stdout; i, M = 0, {}
        for _, p in T:
            j = b.index(b'\n', i); n = int(b[i:j].split()[2]); M[p[:-10]] = json.loads(b[j+1:j+1+n]); i = j+n+2
        json.dump(M, open(f'{raw}/meta.json', 'w'))
    M = json.load(open(f'{raw}/meta.json')); by = collections.defaultdict(dict); [by[tuple(p.split('/')[:2])].__setitem__(p.split('/')[2], m) for p, m in M.items()]; P = []; rolls = []
    for (s, f), m in sorted(by.items()):
        name = {'amd': MD.get(f, f'megadepth_{f}'), 'ms': re.sub(r'_\d+$', '', next(iter(m.values())).get('scene', '')), 's4d': f'yt_{f}'}[SRC[s]]; o = order_video(m) if s == 'Stereo4D' else order_photo(m)
        P.append(dict(src=s, folder=f, name=name, drop=next(iter(m.values())).get('scene') in DROP, n=len(m), order=o[:4*TRY], K={x: m[x]['intrinsics'] for x, _ in o[:4*TRY]})); rolls += [abs(r) for _, r in o if r is not None]
    json.dump(P, open(f'{raw}/pick.json', 'w')); rolls = np.array(rolls); print('folders', len(P), collections.Counter(p['src'] for p in P), 'dropped', [p['folder'] for p in P if p['drop']], 'photos with |roll| > 45: %d of %d, > 20: %d' % ((rolls > 45).sum(), len(rolls), (rolls > 20).sum()))


def fetch(ses, path, count):
    for k in range(12):
        try:
            r = ses.get(f'{URL}/resolve/main/{path}', timeout=60)
            if r.status_code == 200:
                count['bytes'] += len(r.content); return r.content
            count[f'http{r.status_code}'] += 1
            if r.status_code == 404:
                break
            time.sleep(min(300, float(r.headers.get('Retry-After', 0) or 0) or (60 if r.status_code == 429 else 5*(k+1))))
        except Exception as e:
            count[type(e).__name__] += 1; time.sleep(5*(k+1))
    raise IOError(f'gave up on {path}')


def depth_png(b):
    t, i = {}, 8
    while i < len(b):
        n, k = struct.unpack('>I4s', b[i:i+8])
        if k == b'tEXt':
            a, c = b[i+8:i+8+n].split(b'\0', 1); t[a.decode()] = float(c)
        i += 12+n
    v = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if v is None or v.dtype != np.uint16 or v.ndim != 2:
        raise ValueError('not a 16-bit png')
    d = (t['near']*np.exp((v.astype(np.float64)-1)/65533*np.log(t['far']/t['near']))*t.get('unit', 1)).astype(np.float32); d[(v == 0) | (v == 65535)] = 0
    return d, t


def frame(ses, p, f, roll, cnt):
    """-> (dict, info) or raises ValueError with the reason."""
    base = '/'.join((p['src'], p['folder'], f)); roll = None if roll is None else roll+ROLL.get(f"{SRC[p['src']]}_{p['folder']}", 0); K = np.array(p['K'][f], float); fov = float(np.degrees(2*np.arctan(.5/K[0, 0]))); lo, hi = FOV[SRC[p['src']]]
    if not lo <= fov <= hi:
        raise ValueError('focal')
    d, t = depth_png(fetch(ses, base+'/depth_partial.png', cnt)); h, w = d.shape; val = float((d > 0).mean())
    if abs(np.log(K[1, 1]*h/(K[0, 0]*w))) > .05:
        raise ValueError('fx differs from fy')
    if val < .05:
        raise ValueError('valid depth under 5%')
    rgb = cv2.imdecode(np.frombuffer(fetch(ses, base+'/image.jpg', cnt), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None or rgb.shape[:2] != d.shape:
        raise ValueError('image and depth sizes differ')
    if max(h, w) < 320:
        raise ValueError('small image')
    rgb = rgb[..., ::-1]; K = K*np.array([[w], [h], [1.]]); q = 0 if roll is None or abs(roll-90*np.round(roll/90)) > 20 else int(np.round(roll/90)) % 4
    for _ in range(q):             # turn by 90 degrees until upright (np.rot90 is counter-clockwise: new x = y, new y = w - x)
        w0 = rgb.shape[1]; rgb, d = np.rot90(rgb), np.rot90(d); K = np.array([[K[1, 1], 0, K[1, 2]], [0, K[0, 0], w0-K[0, 2]], [0, 0, 1.]])
    h, w = rgb.shape[:2]; k = min(1, SIDE/max(h, w)); W, H = round(w*k), round(h*k); K[0] *= W/w; K[1] *= H/h; j = min(1, DSIDE/max(h, w)); dd = cv2.resize(np.ascontiguousarray(d), (round(w*j), round(h*j)), interpolation=cv2.INTER_NEAREST_EXACT)
    g = d[d > 0]; return dict(rgb=cv2.resize(np.ascontiguousarray(rgb), (W, H), interpolation=cv2.INTER_AREA) if k < 1 else np.ascontiguousarray(rgb), depth=dd, K=K.astype(np.float32)), dict(valid=round(val, 4), p=[round(float(x), 3) for x in np.percentile(g, [1, 50, 99])], hfov=round(float(np.degrees(2*np.arctan(W/2/K[0, 0]))), 2), unit=t.get('unit'), hw=[h, w], turned=q, roll=roll)


def job(a):
    p, out = a; key = f"{SRC[p['src']]}_{p['folder']}"; path = f'{out}/{key}.idx'
    if os.path.exists(path):
        return 0
    import requests
    ses = requests.Session(); ses.trust_env = False; ses.headers['User-Agent'] = 'python-requests'; cnt = collections.Counter(); L, bad = [], []
    for f, roll in p['order'][:TRY]:
        if len(L) == N:
            break
        try:
            z, info = frame(ses, p, f, roll, cnt)
        except (ValueError, IOError, KeyError, cv2.error) as e:
            bad.append((f, repr(e)[:120])); continue
        fn = f'{key}__{f}.npz'; np.savez(f'{out}/{fn}', **z); L.append(dict(id=f"{key}/{f}", family='MetricScenes-video' if key[0] == 's' else 'MetricScenes-photo', folder=key, name=p['name'], npz=fn, **info))
    if any('gave up' in b[1] for b in bad) and len(L) < N:       # network trouble: leave the folder for the next run
        print('RETRY LATER', key, bad[:2], flush=True); return 1
    with open(path+'.part', 'w') as g:
        g.write(json.dumps(dict(L=L, bad=bad, net=dict(cnt), n=p['n']))+'\n')
    os.replace(path+'.part', path); return 0


def folders(out):
    return [json.load(open(f'{out}/{x}')) for x in sorted(os.listdir(out)) if x.endswith('.idx')]


def get(raw, out, mx):
    os.makedirs(out, exist_ok=True); P = [p for p in json.load(open(f'{raw}/pick.json')) if not p['drop']]; Q = []
    for s in SRC:                  # hashed order, so that a partial run is a fair sample
        Q += sorted((p for p in P if p['src'] == s), key=lambda p: hashlib.sha256(('ms:'+p['folder']).encode()).hexdigest())[:mx]
    t0 = time.time(); r = 0; Q = [p for p in Q if not os.path.exists(f"{out}/{SRC[p['src']]}_{p['folder']}.idx")]; print('to do', len(Q), 'folders', flush=True)
    with ProcessPoolExecutor(4) as e:
        for i, x in enumerate(e.map(job, [(p, out) for p in Q])):
            r += x
            if i % 100 == 99:
                print(i+1, 'of', len(Q), round(time.time()-t0), 's', flush=True)
    F = folders(out); c = collections.Counter((f['L'][0]['folder'] if f['L'] else '?').split('_')[0] for f in F); why = collections.Counter(b[1] for f in F for b in f['bad'] if 'gave up' not in b[1]); net = sum((collections.Counter(f['net']) for f in F), collections.Counter())
    open(f'{out}/fail.jsonl', 'w').writelines(json.dumps(dict(folder=i, frame=b[0], why=b[1]))+'\n' for i, f in enumerate(F) for b in f['bad'])
    print('DONE folders', len(F), dict(c), 'frames', sum(len(f['L']) for f in F), 'left for next run', r, 'frames refused', dict(why), 'network', dict(net), flush=True)


def sift(a):
    out, r = a; g = cv2.cvtColor(np.load(f"{out}/{r['npz']}")['rgb'], cv2.COLOR_RGB2GRAY); k = 800/max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g; q, d = cv2.SIFT_create(1200, contrastThreshold=.02).detectAndCompute(g, None)
    if d is None or len(q) < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), 1.
    i = np.argsort([-x.response for x in q])[:1200]; d = np.sqrt(d/np.maximum(d.sum(1, keepdims=True), 1e-6)); return np.array([x.pt for x in q], np.float32)[i], d[i], min(k, 1.)


def verify(a):
    i, j, x, y = a
    try:
        F, m = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 1.5, .9999, 5000)
    except cv2.error:              # OpenCV stops on some degenerate sets; use its older routine
        F, m = cv2.findFundamentalMat(x, y, cv2.FM_RANSAC, 1.5, .999)
    if m is None:
        return i, j, 0, 0, 0, 0, x, y
    m = m.ravel() > 0; k = lambda q: len({(int(u//40), int(v//40)) for u, v in q[m]}); s = float(np.median(np.linalg.norm(x[m]-y[m], axis=1))) if m.any() else 0; return i, j, len(x), int(m.sum()), min(k(x), k(y)), round(s, 1), x[m][:200], y[m][:200]


def match(raw, out):
    import torch
    R = [r for f in folders(out) for r in f['L']]; n, S = len(R), 1200; t0 = time.time(); dn = f'{raw}/match_done.json'; done = set(json.load(open(dn))) if os.path.exists(dn) else set()      # frames already matched against each other
    with ProcessPoolExecutor(8) as e:
        Q = list(e.map(sift, [(out, r) for r in R], chunksize=16))
        print('sift', n, round(time.time()-t0), 's', flush=True); D = torch.zeros(n, S, 128, dtype=torch.float16, device='cuda'); V = torch.zeros(n, S, dtype=torch.bool, device='cuda'); fo = {k: i for i, k in enumerate(sorted({r['folder'] for r in R}))}; fid = torch.tensor([fo[r['folder']] for r in R], device='cuda')
        for i, (_, d, _) in enumerate(Q):
            D[i, :len(d)] = torch.from_numpy(d).cuda().half(); V[i, :len(d)] = True
        job, tot = [], 0; old = torch.tensor([r['id'] in done for r in R], device='cuda'); print('already matched', int(old.sum()), flush=True)

        def near(i, b, S):         # mutual nearest neighbours with a .8 ratio test
            s = torch.einsum('ac,bdc->bad', D[i, :S], D[b, :S]); s.masked_fill_(~V[i, :S][None, :, None], -1); s.masked_fill_(~V[b, :S][:, None], -1); back = s.argmax(1); v, k = s.max(2); s.scatter_(2, k[..., None], -1); v, w = v.float(), s.amax(2).float()
            good = (torch.gather(back, 1, k) == torch.arange(S, device='cuda')[None]) & (2-2*v < .64*(2-2*w)) & (v > .7); return good.sum(1), good, k
        for i in range(n):         # screen with the 500 strongest points: a pair must stand out from what this image gives by chance; then all 1200 points
            J = torch.where((torch.arange(n, device='cuda') > i) & (fid != fid[i]) & ~(old & old[i]))[0]
            if not len(J):
                continue
            c = torch.cat([near(i, b, 500)[0] for b in J.split(512)]); tot += len(J); lim = max(9, 3*float(c.float().median())); J = J[c >= lim]; J = J[torch.argsort(-c[c >= lim])[:100]]
            for b in J.split(64):
                c, good, k = near(i, b, S)
                for q in torch.where(c >= 20)[0].tolist():
                    g = good[q]; job.append((i, int(b[q]), Q[i][0][g.nonzero()[:, 0].cpu().numpy()], Q[int(b[q])][0][k[q, g].cpu().numpy()]))
            if i % 500 == 0:
                print(i, n, tot, 'pairs', len(job), 'to verify', round(time.time()-t0), 's', flush=True)
        G = [g for g in e.map(verify, job, chunksize=64) if g[3] >= 18 and g[3] >= .4*g[2] and g[4] >= 6]
    open(f'{raw}/pairs.jsonl', 'a').writelines(json.dumps(dict(a=R[i]['id'], b=R[j]['id'], fa=R[i]['folder'], fb=R[j]['folder'], raw=m, inl=k, cells=c, shift=s, pa=(x/Q[i][2]).round(1).tolist(), pb=(y/Q[j][2]).round(1).tolist()))+'\n' for i, j, m, k, c, s, x, y in sorted(G, key=lambda g: -g[3])); json.dump(sorted(done | {r['id'] for r in R}), open(dn, 'w')); print('DONE pairs', tot, 'verified', len(job), 'kept', len(G), round(time.time()-t0), 's', flush=True)


def black(a):
    return float((np.load(a)['rgb'].max(2) <= 6).mean())


def place(raw, out):
    """Best cosine between the frames of every two folders, at least one of them a video, over MoGe-2's frozen encoder (tokens centred on the mean of the set); pairs above ALIKE go to place.jsonl. Photo folders are not joined to each other: they carry names, and cathedrals look alike."""
    import torch
    import models
    I = [json.loads(x) for x in open(f'{out}/index.jsonl')]; bb = models.load('moge2').m.encoder.backbone.float(); mu, sd = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((.485, .456, .406), (.229, .224, .225))); T = [[] for _ in range(4)]

    class D(torch.utils.data.Dataset):
        def __len__(self):
            return len(I)

        def __getitem__(self, i):
            return torch.from_numpy(cv2.resize(np.load(f"{out}/{I[i]['npz']}")['rgb'], (448, 448), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)
    with torch.inference_mode():
        for x in torch.utils.data.DataLoader(D(), batch_size=32, num_workers=6):
            with torch.autocast('cuda', torch.float16):
                o = bb.get_intermediate_layers((x.cuda().float()/255-mu)/sd, [17, 23], return_class_token=True)
            [t.append(torch.nn.functional.normalize(v.float(), dim=1)) for t, v in zip(T, [v for p, c in o for v in (p.float().mean(1), c)])]
        T = [torch.cat(t) for t in T]; T = [torch.nn.functional.normalize(t-t.mean(0), dim=1) for t in T]; A = (T[3] @ T[3].T).cpu().numpy(); B = (sum(t @ t.T for t in T)/4).cpu().numpy()
    fo = np.array([r['id'].split('/')[0] for r in I]); v = np.array([f[:3] == 's4d' for f in fo]); a, b = np.where(np.triu((v[:, None] | v[None]) & (fo[:, None] != fo[None]) & ((A > ALIKE[0]) | (B > ALIKE[1])))); P = {}
    for i, j in sorted(zip(a, b), key=lambda q: -max(A[q]/ALIKE[0], B[q]/ALIKE[1])):
        P.setdefault((fo[i], fo[j]), dict(fa=fo[i], fb=fo[j], a=I[i]['id'], b=I[j]['id'], cls=round(float(A[i, j]), 3), mix=round(float(B[i, j]), 3)))
    with open(f'{raw}/place.jsonl', 'w') as g:
        [g.write(json.dumps(p)+'\n') for p in P.values()]
    print('frames', len(I), 'frame pairs above', ALIKE, len(a), 'folder pairs', len(P))


def index(raw, out):
    """Union of folders by name, by the two hand lists, by every verified match of `match` (18 or more inliers) and by every look-alike pair of `place`; wrong links only make a site larger, never split one."""
    F = [f for f in folders(out) if f['L']]; name = {f"{SRC[p['src']]}_{p['folder']}": p['name'] for p in json.load(open(f'{raw}/pick.json'))}; key = {f['L'][0]['folder']: name[f['L'][0]['folder']] for f in F}; up = {}

    def root(x):
        while up.setdefault(x, x) != x:
            x = up[x]
        return x

    def join(x, y):
        a, b = sorted((root(x), root(y)), key=lambda x: (x.startswith('yt_'), x)); up[b] = a        # a landmark name wins over a video id
        return a != b
    for g in NEAR:
        [up.__setitem__(root(x), root(g[0])) for x in g[1:]]
    known = set(key.values()); ab = set()
    for g, v in SEEN.items():
        v = [g]*(g in known)+['yt_'+x for x in v.split()]; ab |= set(v)-known; [join(v[0], x) for x in v[1:]]
    print('videos joined by eye:', sum(len(v.split()) for v in SEEN.values()), 'in', len(SEEN), 'groups | ids not in the data:', sorted(ab))
    pan = [r['id'] for f in F for r in f['L'] if max(r['hw']) > 2.2*min(r['hw'])]; [f.__setitem__('L', [r for r in f['L'] if r['id'] not in pan]) for f in F]; seen, dup = set(), 0           # MegaScenes numbers photos per landmark, so one photo can sit in two reconstructions: keep the first
    for f in F:
        for r in list(f['L']):
            k = (key[r['folder']], r['id'].split('/')[1]); dup += k in seen; [f['L'].remove(r) for _ in range(k in seen)]; seen.add(k)
    print('same photo in two folders, second copy left out:', dup, '| stitched panoramas (longer than 2.2 : 1) left out:', len(pan))
    V = [r for f in F for r in f['L'] if r['id'][0] == 's']; bf = f'{raw}/black.json'; B = json.load(open(bf)) if os.path.exists(bf) else {}; todo = [r for r in V if r['id'] not in B]
    with ProcessPoolExecutor(4) as e:
        B.update(zip([r['id'] for r in todo], e.map(black, [f"{out}/{r['npz']}" for r in todo], chunksize=32)))
    json.dump(B, open(bf, 'w')); card = {i for i, b in B.items() if b > .8}; print('video frames over 80% black (title cards, a few night shots) left out:', sum(r['id'] in card for r in V)); [f.__setitem__('L', [r for r in f['L'] if r['id'] not in card]) for f in F]
    for w in ('pairs', 'place'):
        L = [json.loads(x) for x in open(f'{raw}/{w}.jsonl')] if os.path.exists(f'{raw}/{w}.jsonl') else []
        print(f'{w}.jsonl: links', len(L), 'joins made', sum(join(key[p['fa']], key[p['fb']]) for p in L if not (p['a'] in card or p['b'] in card or p['fa'] not in key or p['fb'] not in key or any({p['fa'], p['fb']} == s for s in SKIP))))
    sc = {k: root(v) for k, v in key.items()}; F = [f for f in F if f['L']]
    with open(f'{out}/index.jsonl', 'w') as g:
        for f in F:
            [g.write(json.dumps(dict(id=r['id'], family=r['family'], scene=sc[r['folder']], npz=r['npz']))+'\n') for r in f['L'] if os.path.exists(f"{out}/{r['npz']}")]
    json.dump(sc, open(f'{raw}/sites.json', 'w'), indent=0, ensure_ascii=False)
    for s in ('MetricScenes-photo', 'MetricScenes-video'):
        L = [r for f in F for r in f['L'] if r['family'] == s]; n = collections.Counter(sc[r['folder']] for r in L); v = np.array([r['valid'] for r in L]); z = np.array([r['p'] for r in L]); h = np.array([r['hfov'] for r in L])
        print(s, 'folders', len({r['folder'] for r in L}), 'sites', len(n), 'frames', len(L), 'frames per site min/med/max', min(n.values()), int(np.median(list(n.values()))), max(n.values()), 'largest', n.most_common(4), '\n  valid 5/50/95 %', np.percentile(v, [5, 50, 95]).round(3), 'depth p1 p50 p99, median over frames', np.median(z, 0).round(2), 'range of p50', np.percentile(z[:, 1], [0, 5, 95, 100]).round(2), 'hfov 5/50/95 %', np.percentile(h, [5, 50, 95]).round(1), 'distinct at .1 deg', len(set(h.round(1))), 'at 1 deg', len(set(h.round(0))), 'turned', collections.Counter(r['turned'] for r in L), 'unit', collections.Counter(r['unit'] for r in L).most_common(4))


def check(raw, out):
    """Up to 300 frames for predict.py: 75 AerialMegaDepth, 75 MegaScenes, 150 Stereo4D, one a folder, chosen by hash."""
    os.makedirs(f'{raw}/check', exist_ok=True); sc = {r['id']: r for r in map(json.loads, open(f'{out}/index.jsonl'))}; h = lambda x: hashlib.sha256(('mscheck:'+x).encode()).hexdigest(); by = collections.defaultdict(list); [by[i.split('/')[0]].append(i) for i in sc]; L = []
    for s, n in (('amd', 75), ('ms', 75), ('s4d', 150)):
        L += [min(by[f], key=h) for f in sorted((f for f in by if f.split('_')[0] == s), key=h)[:n]]
    open(f'{raw}/check/index.jsonl', 'w').writelines(json.dumps(dict(sc[i], npz=os.path.relpath(f"{out}/{sc[i]['npz']}", f'{raw}/check')))+'\n' for i in L); print('check set', len(L))


def rays(K, h, w, H, W):
    x, y = np.meshgrid((np.arange(w)+.5)*W/w, (np.arange(h)+.5)*H/h); return np.stack([(x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones_like(x)], -1)


def lift(z, q):
    """Pixels q of the rgb -> metric points of the stored depth (z = 0 where unknown)."""
    d, K, (H, W) = z; q = np.array(q, float); a = np.minimum((q*[d.shape[1]/W, d.shape[0]/H]).astype(int), [d.shape[1]-1, d.shape[0]-1]); g = d[a[:, 1], a[:, 0]].astype(float); return np.concatenate([(q-K[:2, 2])/K[[0, 1], [0, 1]]*g[:, None], g[:, None]], 1)


def ratio(A, B, rng):
    """Matched points of two frames: median and quartile spread of ln(distance between two points in A / the same distance in B)."""
    m = (A[:, 2] > 0) & (B[:, 2] > 0); A, B = A[m], B[m]
    if len(A) < 12:
        return None
    i, j = rng.integers(0, len(A), (2, 2000)); a, b = np.linalg.norm(A[i]-A[j], axis=1), np.linalg.norm(B[i]-B[j], axis=1); k = (a > np.median(a)) & (b > 0); e = np.log(a[k]/b[k]); return float(np.median(e)), float(np.percentile(e, 75)-np.percentile(e, 25)), float(np.median(np.r_[A[:, 2], B[:, 2]]))


def frame3(out, r):
    z = np.load(f"{out}/{r['npz']}"); return z['depth'], z['K'].astype(float), z['rgb'].shape[:2]


def within1(a):
    out, L = a; Q = [sift((out, r)) for r in L]; Z = [frame3(out, r) for r in L]; bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True); o = []; rng = np.random.default_rng(0)
    for i in range(len(L)):
        for j in range(i+1, len(L)):
            if len(Q[i][0]) < 20 or len(Q[j][0]) < 20:
                continue
            M = [m for m in bf.match(Q[i][1], Q[j][1]) if m.distance < .7]
            if len(M) < 30:
                continue
            _, _, n, k, c, s, x, y = verify((i, j, Q[i][0][[m.queryIdx for m in M]], Q[j][0][[m.trainIdx for m in M]]))
            if k >= 30 and c >= 8:
                e = ratio(lift(Z[i], x/Q[i][2]), lift(Z[j], y/Q[j][2]), rng)
                if e and e[1] < .2:
                    o.append(dict(folder=L[0]['folder'], a=L[i]['id'], b=L[j]['id'], e=round(e[0], 4), iqr=round(e[1], 4), z=round(e[2], 2), inl=k, shift=s))
    return o


def within(raw, out):
    """Same test between the frames of one folder. A photo folder is one reconstruction, so it must agree; each video clip was scaled on its own."""
    F = [(out, f['L']) for f in folders(out) if len(f['L']) > 1]; t0 = time.time()
    with ProcessPoolExecutor(4) as e:
        R = [r for x in e.map(within1, F, chunksize=8) for r in x]
    open(f'{raw}/within.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in R); print('folders', len(F), 'frame pairs', len(R), round(time.time()-t0), 's')
    for s in ('amd', 'ms', 's4d'):
        G = collections.defaultdict(list); [G[r['folder']].append(r) for r in R if r['folder'].split('_')[0] == s]; v = np.array([(np.median([abs(r['e']) for r in g]), max(abs(r['e']) for r in g), np.median([r['z'] for r in g])) for g in G.values()]); print('WITHIN', s, 'folders', len(v), 'median |ln ratio| %.3f' % np.median(v[:, 0]), '90%% %.3f' % np.percentile(v[:, 0], 90), 'folders with a pair over .2: %d, over .5: %d' % ((v[:, 1] > .2).sum(), (v[:, 1] > .5).sum()))
        for a, b in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 1e9)):
            w = v[(v[:, 2] >= a) & (v[:, 2] < b)]; len(w) and print('    depth %g to %g m: folders %d, median %.3f, 75%% %.3f, 90%% %.3f' % (a, b, len(w), *np.percentile(w[:, 0], [50, 75, 90])))


def scale(raw, out):
    """Do independent reconstructions of one place agree on size? For matched points in frames of two folders, median ln ratio of point-to-point distances; no poses needed."""
    npz = {r['id']: r['npz'] for r in map(json.loads, open(f'{out}/index.jsonl'))}; P = [p for p in map(json.loads, open(f'{raw}/pairs.jsonl')) if p['a'] in npz and p['b'] in npz]; Z = {}; by = collections.defaultdict(list); rng = np.random.default_rng(0)
    for p in P:
        for i in (p['a'], p['b']):
            Z[i] = Z[i] if i in Z else frame3(out, dict(npz=npz[i]))
        e = ratio(lift(Z[p['a']], p['pa']), lift(Z[p['b']], p['pb']), rng)
        if e:
            by[tuple(sorted((p['fa'], p['fb'])))].append((e[0]*(1 if p['fa'] < p['fb'] else -1), e[1]))
    S = collections.defaultdict(list)
    for (a, b), v in by.items():
        v = [x[0] for x in v if x[1] < .2]       # spread inside one image pair must be small, or the matches or depths are bad
        if v:
            S['-'.join(sorted((a.split('_')[0], b.split('_')[0])))].append((float(np.median(v)), a, b, len(v)))
    for s, v in S.items():
        e = np.array([x[0] for x in v]); print('SCALE', s, 'folder pairs', len(v), 'ln ratio median %.3f' % np.median(e), 'median |.| %.3f' % np.median(abs(e)), '90%% of |.| %.3f' % np.percentile(abs(e), 90), 'over .2:', int((abs(e) > .2).sum()), 'worst', sorted(((round(x[0], 2),)+x[1:] for x in v), key=lambda x: -abs(x[0]))[:6])


def agree(V, f, ray):
    """Points of each view carried into every other view, pose translations times f, both depths read as z or both as ray distance: median |ln(carried / stored)| over view pairs, and the number of points within 2%."""
    o, n = [], 0
    for i, (_, q, nn, dv, _, _, _, Ri, ti) in enumerate(V):
        for j, (e, _, _, _, K, H, W, Rj, tj) in enumerate(V):
            if i == j:
                continue
            Y = (q*(dv/nn if ray else dv)[:, None]-f*ti) @ Ri @ Rj.T+f*tj; Y = Y[Y[:, 2] > 0]
            if len(Y) < 50:
                continue
            a = np.floor(np.stack([Y[:, 0]/Y[:, 2]*K[0, 0]+K[0, 2], Y[:, 1]/Y[:, 2]*K[1, 1]+K[1, 2]], 1)*[e.shape[1]/W, e.shape[0]/H]).astype(int); k = (a >= 0).all(1) & (a[:, 0] < e.shape[1]) & (a[:, 1] < e.shape[0]); g = e[a[k, 1], a[k, 0]]; l = np.linalg.norm(Y[k], axis=1) if ray else Y[k, 2]; l, g = l[g > 0], g[g > 0]
            if len(l) > 100:
                r = np.abs(np.log(l/g)); o.append(np.median(np.minimum(r, .5))); n += int((r < .02).sum())
    return (float(np.median(o)) if o else np.nan), n


def conv(raw, out, maps):
    F = [f for f in folders(out) if f['L']]; sel = {json.loads(x)['id'] for x in open(f'{raw}/check/index.jsonl')} if os.path.exists(f'{raw}/check/index.jsonl') else set(); A, B, G = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list); M = json.load(open(f'{raw}/meta.json')); inv = {v: k for k, v in SRC.items()}
    for f in F:
        L = f['L']; Z = {}; s = L[0]['folder'].split('_')[0]
        for r in L:
            if r['id'] in sel or s != 's4d':
                z = np.load(f"{out}/{r['npz']}"); d, K, (H, W) = z['depth'], z['K'].astype(float), z['rgb'].shape[:2]; h, w = d.shape; q = rays(K, h, w, H, W); Z[r['id']] = (d, q, np.linalg.norm(q, axis=-1), K, H, W, r)
        for i, (d, q, n, K, H, W, r) in Z.items():
            fm = f"{maps}/{i.replace('/', '__')}.npy"
            if i in sel and os.path.exists(fm):       # slope of ln(raw / MoGe-2 z) on ln(sec of the off-axis angle): 0 if raw is z, 1 if raw is ray distance
                p = cv2.resize(np.load(fm).astype(np.float32), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST); m = (d > 0) & np.isfinite(p) & (p > 0)
                if m.sum() > 500:
                    y = np.log(d[m]/p[m]); y -= np.median(y); x = np.log(n[m]); g = np.abs(y) < .3; x, y = x[g], y[g]
                    if x.std() > .02:
                        A[s].append((np.polyfit(x, y, 1)[0], x.std()))
            if i in sel:                              # flat patches: which reading makes walls and ground flatter
                h, w = d.shape; b = min(h, w)//3
                for y0 in range(0, h-b+1, b):
                    for x0 in range(0, w-b+1, b):
                        e, nn, qq = d[y0:y0+b, x0:x0+b], n[y0:y0+b, x0:x0+b], q[y0:y0+b, x0:x0+b]; m = e > 0
                        if m.mean() > .9 and nn[m].std() > .02:
                            v = []
                            for c in (1, nn[m]):
                                X = (qq[m]*(e[m]/c)[:, None] if np.ndim(c) else qq[m]*e[m][:, None])[::7]; X0 = X-X.mean(0); u, sv, vt = np.linalg.svd(X0, full_matrices=False); v.append(sv[2]/np.sqrt(len(X))/np.median(e[m]))
                            if min(v) < .01:
                                G[s].append((v[0], v[1]))
        V = []
        for i, (d, q, n, K, H, W, r) in Z.items():
            if s != 's4d' and not r['turned']:
                m = M[f"{inv[s]}/{L[0]['folder'].split('_', 1)[1]}/{i.split('/')[1]}"]; k = np.flatnonzero(d.ravel() > 0); k = k[::max(1, len(k)//3000)]; V.append((d, q.reshape(-1, 3)[k], n.ravel()[k], d.ravel()[k], K, H, W, rot(m['quaternion']), np.array(m['translation'])))
        if len(V) > 1:                                # best factor on the pose translations, coarse then fine, for each reading on its own; stored poses of MegaScenes are not in metres
            o = []
            for ray in (0, 1):
                f = max(np.exp(np.linspace(-4, 4, 81)), key=lambda x: agree(V, x, ray)[1]); f = max(f*np.exp(np.linspace(-.1, .1, 21)), key=lambda x: agree(V, x, ray)[1]); o += [*agree(V, f, ray), f]
            if o[1] > 300 and np.isfinite(o[0]) and np.isfinite(o[3]):
                B[s].append((o[0], o[3], o[1], o[4], o[2]))
    for s, v in A.items():
        v = np.array(v); w = v[:, 1]**2; print('SLOPE', s, 'frames', len(v), 'weighted mean %.3f' % ((v[:, 0]*w).sum()/w.sum()), 'median %.3f' % np.median(v[:, 0]), 'quartiles', np.percentile(v[:, 0], [25, 75]).round(3), 'se of median about %.3f' % (1.25*v[:, 0].std()/len(v)**.5))
    for s, v in B.items():
        v = np.array(v); print('TWO VIEW', s, 'folders', len(v), 'median |ln ratio| read as z %.4f as ray %.4f' % tuple(np.median(v[:, :2], 0)), 'z smaller in %.3f' % (v[:, 0] < v[:, 1]).mean(), 'z has more points within 2%% in %.3f' % (v[:, 2] > v[:, 3]).mean(), '| factor on translations 5/50/95 %', np.percentile(v[:, 4], [5, 50, 95]).round(3), 'within 3%% of 1: %.2f' % (np.abs(np.log(v[:, 4])) < .03).mean())
    for s, v in G.items():
        v = np.array(v); print('FLAT', s, 'patches', len(v), 'rms / depth read as z %.5f as ray %.5f' % tuple(np.median(v, 0)), 'z flatter in %.3f' % (v[:, 0] < v[:, 1]).mean())


def main(argc, *argv):
    step, raw = argv[1:3]
    dict(pick=lambda: pick(raw), get=lambda: get(raw, argv[3], int(argv[4]) if argc > 4 else 10**9), match=lambda: match(raw, argv[3]), place=lambda: place(raw, argv[3]), index=lambda: index(raw, argv[3]), check=lambda: check(raw, argv[3]), scale=lambda: scale(raw, argv[3]), within=lambda: within(raw, argv[3]), conv=lambda: conv(raw, argv[3], argv[4]))[step]()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
