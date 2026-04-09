import re
with open('eval_scores.txt', 'r', encoding='utf-16le') as f:
    text = f.read()

# remove carriage returns to fix parsing
clean_text = re.sub(r'.*\r', '', text)

with open('clean_scores.txt', 'w', encoding='utf-8') as f:
    f.write(text[text.find('CLASSIFICATION REPORT'):])
