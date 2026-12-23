import html, re, sys
def main(argc, *argv):
    for p in argv[1:]:
        s = open(p, encoding='utf8', errors='ignore').read(); s = re.sub(r'(?s)<(script|style|head|nav|svg|annotation)[^>]*>.*?</\1>', ' ', s); s = re.sub(r'(?i)</(p|div|tr|h[1-6]|li|figcaption|section)>', '\n', s); s = re.sub(r'(?i)</t[dh]>', ' | ', s); s = html.unescape(re.sub(r'<[^>]+>', '', s)); s = re.sub(r'[ \t\xa0]+', ' ', s); s = re.sub(r'\s*\n\s*', '\n', s); open(p.rsplit('.', 1)[0]+'.txt', 'w').write(s); print(p, len(s), s[:150].replace('\n', ' / '))
    return 0
if __name__ == '__main__':
    a = sys.argv; exit(main(len(a), *a))
