"""Count words in the post body, excluding references and figures (captions and widget labels)."""
import re, html, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'posts', 'generalization', 'index.html')
s = open(p, encoding='utf-8').read()
main = s.split('<body>')[1].split('<section class="col refs">')[0]
main = re.sub(r'<figure.*?</figure>', ' ', main, flags=re.S)   # figures, captions and widget labels are not counted
main = re.sub(r'<(aside|nav) class="(side|map)".*?</(aside|nav)>', ' ', main, flags=re.S)   # nor are the two copies of the contents list
t = html.unescape(re.sub(r'<[^>]+>', ' ', re.sub(r'<script.*?</script>', '', main, flags=re.S)))
n = len(t.split()); print(f'{n} words (limit 1200)', 'OK' if n <= 1200 else 'OVER')
