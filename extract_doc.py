#!/usr/bin/env python3
"""
从 Docusaurus SingleFile HTML 中提取 theme-doc-markdown 内容并转换为 Markdown
"""

import re
import os
from pathlib import Path

HTML_DIR = Path(__file__).parent / "code" / "doc" / "official"
OUTPUT_DIR = Path(__file__).parent / "code" / "doc" / "official" / "extracted_md"


def extract_markdown_content(html_content: str) -> str:
    """提取 <div class="theme-doc-markdown markdown">...</div> 包裹的内容"""
    content = html_content.replace('&quot;', '"')

    pattern = r'<div class="theme-doc-markdown markdown"[^>]*>'
    match = re.search(pattern, content)
    if not match:
        return ""

    start_pos = match.end()
    depth = 1
    pos = start_pos

    while depth > 0 and pos < len(content):
        next_open = content.find('<div', pos)
        next_close = content.find('</div>', pos)

        if next_close == -1:
            break

        if next_open != -1 and next_open < next_close:
            depth += 1
            pos = next_open + 4
        else:
            depth -= 1
            if depth == 0:
                return content[start_pos:next_close]
            pos = next_close + 6

    return ""


def html_to_markdown(html_content: str) -> str:
    """将简单的 HTML 转换为 Markdown"""
    content = html_content

    # 移除所有 class 和 style 属性
    content = re.sub(r'\s*class="[^"]*"', '', content)
    content = re.sub(r'\s*style="[^"]*"', '', content)

    # 处理标题
    content = re.sub(r'<h1[^>]*>(.*?)</h1>', r'# \1\n\n', content, flags=re.DOTALL)
    content = re.sub(r'<h2[^>]*>(.*?)</h2>', r'## \1\n\n', content, flags=re.DOTALL)
    content = re.sub(r'<h3[^>]*>(.*?)</h3>', r'### \1\n\n', content, flags=re.DOTALL)
    content = re.sub(r'<h4[^>]*>(.*?)</h4>', r'#### \1\n\n', content, flags=re.DOTALL)

    # 处理代码块
    content = re.sub(r'<pre[^>]*><code[^>]*>(.*?)</code></pre>',
                     lambda m: f'```\n{strip_tags(m.group(1))}\n```\n\n', content, flags=re.DOTALL)
    content = re.sub(r'<code>(.*?)</code>', r'`\1`', content, flags=re.DOTALL)

    # 处理链接
    content = re.sub(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r'[\2](\1)', content, flags=re.DOTALL)

    # 处理加粗和斜体
    content = re.sub(r'<strong[^>]*>(.*?)</strong>', r'**\1**', content, flags=re.DOTALL)
    content = re.sub(r'<b[^>]*>(.*?)</b>', r'**\1**', content, flags=re.DOTALL)
    content = re.sub(r'<em[^>]*>(.*?)</em>', r'*\1*', content, flags=re.DOTALL)
    content = re.sub(r'<i[^>]*>(.*?)</i>', r'*\1*', content, flags=re.DOTALL)

    # 处理列表
    content = re.sub(r'<ul[^>]*>', '', content)
    content = re.sub(r'</ul>', '\n', content)
    content = re.sub(r'<ol[^>]*>', '', content)
    content = re.sub(r'</ol>', '\n', content)
    content = re.sub(r'<li[^>]*>(.*?)</li>', r'- \1\n', content, flags=re.DOTALL)

    # 处理段落和换行
    content = re.sub(r'<p[^>]*>(.*?)</p>', r'\1\n\n', content, flags=re.DOTALL)
    content = re.sub(r'<br\s*/?>', '\n', content)

    # 处理表格 - Docusaurus SingleFile 导出的表格结构特殊：
    # <thead><tr><th>xxx<th>yyy<th>zzz<tbody><tr><td>aaa<td>bbb<td>ccc...
    # 没有 </th>, </td>, </tr>, </thead>, </tbody> 等闭合标签
    def convert_table(match):
        table_html = match.group(0)
        rows = []

        # 移除 thead/tbody 标签，保留内容
        table_body = re.sub(r'</?(thead|tbody)[^>]*>', '', table_html)

        # 用 <tr> 分割行
        tr_parts = re.split(r'<tr[^>]*>', table_body)
        for i, part in enumerate(tr_parts):
            if not part.strip():
                continue
            # 提取所有 <th> 或 <td> 的内容
            cells = re.findall(r'<t[hd][^>]*>([^<]+)', part)
            if cells:
                rows.append('| ' + ' | '.join(cells) + ' |')
                # 第一行作为表头，添加分隔行
                if len(rows) == 1:
                    rows.append('| ' + ' | '.join(['---'] * len(cells)) + ' |')

        return '\n'.join(rows) + '\n' if rows else ''

    content = re.sub(r'<table[^>]*>.*?</table>', convert_table, content, flags=re.DOTALL)

    # 移除剩余的 HTML 标签
    content = strip_tags(content)

    # 清理多余的空行
    content = re.sub(r'\n{3,}', '\n\n', content)

    return content.strip()


def strip_tags(text: str) -> str:
    """移除所有剩余的 HTML 标签"""
    return re.sub(r'<[^>]+>', '', text)


def process_file(html_path: Path) -> str:
    """处理单个 HTML 文件"""
    print(f"处理: {html_path.name}")

    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()

    # 提取 markdown 内容
    md_content = extract_markdown_content(html_content)

    if not md_content:
        print(f"  警告: 未找到 theme-doc-markdown 内容")
        return ""

    # 转换为 Markdown
    markdown = html_to_markdown(md_content)

    return markdown


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    html_files = list(HTML_DIR.glob("*.html"))

    for html_path in html_files:
        print(f"\n处理文件: {html_path.name}")
        markdown = process_file(html_path)

        if markdown:
            output_path = OUTPUT_DIR / f"{html_path.stem}.md"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown)
            print(f"  已保存: {output_path}")
        else:
            print(f"  跳过 (无内容)")


if __name__ == "__main__":
    main()