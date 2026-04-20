import re

with open('code/doc/official/数据协议.html', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace('&quot;', '"')

match = re.search(r'<div class="theme-doc-markdown markdown"[^>]*>(.*?)</div>', content, re.DOTALL)
if match:
    html = match.group(1)
    tables = re.findall(r'<table[^>]*>.*?</table>', html, re.DOTALL)
    print(f"Found {len(tables)} tables")
    if tables:
        t = tables[0]
        print("Full table:")
        print(t)
        print("---")
        # 试一下不包含 thead/tbody 的解析
        print("TH pattern:", re.findall(r'<th[^>]*>([^<]+)', t))
