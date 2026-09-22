"""
Deterministic Guideline Text Extraction & Normalization Pipeline (Tier 2)
Processes raw publisher files from Code/data/raw_sources/ into normalized plain text in Code/data/extracted_text/.

Features:
- Detects HTML vs Markdown automatically
- Uses BeautifulSoup to strip <script>, <style>, <nav>, <header>, <footer>
- Extracts paragraphs with clean '\\n\\n' boundaries
- Normalizes Unicode NFKC, non-breaking spaces, zero-width chars, soft hyphens
- Normalizes curly quotes and dashes
- Strips reference bibliographies and web footers
"""

import os
import re
import hashlib
import unicodedata
import bs4

def clean_html_content(raw_str: str) -> str:
    soup = bs4.BeautifulSoup(raw_str, 'html.parser')
    
    # Remove navigation, scripts, styles, headers, footers
    for elem in soup(['script', 'style', 'nav', 'header', 'footer', 'iframe', 'noscript']):
        elem.decompose()
        
    # Extract text from main content if available, else whole body
    main = soup.find('main') or soup.find('article') or soup.find('div', class_=re.compile(r'content|body|guidance', re.I)) or soup
    
    # Convert block elements to newlines
    for br in main.find_all('br'):
        br.replace_with('\n')
    for p in main.find_all(['p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'tr']):
        p.insert_before('\n\n')
        p.insert_after('\n\n')
        
    text = main.get_text()
    return text

def clean_markdown_links(text: str) -> str:
    return re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

def clean_boilerplate(text: str) -> str:
    # If "Recommendations" header exists, start from there if it's in the first 5000 chars
    rec_pos = text.find("## Recommendations")
    if rec_pos == -1:
        rec_pos = text.find("### Recommendations")
    if rec_pos == -1:
        rec_pos = text.find("\nRecommendations\n")
    if 0 < rec_pos < 6000:
        text = text[rec_pos:]
        
    # Remove trailing boilerplate (footers, references lists, update history)
    footer_markers = [
        "## Finding more information and committee details",
        "## Update information",
        "## References",
        "### References",
        "## REFERENCES",
        "### REFERENCES",
        "\nReferences\n",
        "- Facebook\n",
        "Vulnerability Disclosure Policy"
    ]
    for marker in footer_markers:
        idx = text.find(marker)
        if idx > 3000:
            text = text[:idx]

    return text

def normalize_text(raw_bytes: bytes) -> str:
    raw_str = raw_bytes.decode('utf-8', errors='ignore')
    
    # Check if raw text is HTML
    if "<html" in raw_str.lower() or "<!doctype" in raw_str.lower() or "<div" in raw_str.lower():
        text = clean_html_content(raw_str)
    else:
        text = raw_str
        
    # Unicode NFKC
    norm = unicodedata.normalize('NFKC', text)
    
    # Whitespace and character standardizations
    norm = norm.replace('\u00a0', ' ')
    norm = norm.replace('\u200b', '')
    norm = norm.replace('\xad', '')
    norm = norm.replace('’', "'").replace('‘', "'")
    norm = norm.replace('“', '"').replace('”', '"')
    norm = norm.replace('—', '-').replace('–', '-')
    
    norm = clean_markdown_links(norm)
    norm = clean_boilerplate(norm)
    
    # Deduplicate repeated adjacent lines / bullet fragments
    lines = [l.strip() for l in norm.split('\n')]
    cleaned_lines = []
    for l in lines:
        if l == '-' or l == '#' or not l:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
        else:
            # Drop exact duplicate of the immediate previous line
            if cleaned_lines and l == cleaned_lines[-1] and len(l) > 15:
                continue
            cleaned_lines.append(l)
            
    # Collapse multiple blank lines into double newline
    paragraphs = []
    curr = []
    for l in cleaned_lines:
        if not l:
            if curr:
                paragraphs.append(' '.join(curr))
                curr = []
        else:
            curr.append(l)
    if curr:
        paragraphs.append(' '.join(curr))
        
    return '\n\n'.join(paragraphs).strip()

def run_extraction():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw_sources")
    out_dir = os.path.join(base_dir, "data", "extracted_text")
    os.makedirs(out_dir, exist_ok=True)
    
    raw_files = sorted([f for f in os.listdir(raw_dir) if f.endswith('.md') or f.endswith('.html') or f.endswith('.txt')])
    
    manifest = {}
    total_words = 0
    
    print(f"=== Extracting {len(raw_files)} Authentic Guideline Documents ===")
    
    for fname in raw_files:
        raw_path = os.path.join(raw_dir, fname)
        with open(raw_path, 'rb') as rf:
            raw_bytes = rf.read()
            
        assert len(raw_bytes) >= 10_000, f"Raw file {fname} is too small ({len(raw_bytes)} bytes)!"
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        
        normalized = normalize_text(raw_bytes)
        
        stem = os.path.splitext(fname)[0]
        out_fname = f"{stem}.txt"
        out_path = os.path.join(out_dir, out_fname)
        
        with open(out_path, 'w', encoding='utf-8') as out_f:
            out_f.write(normalized)
            
        wc = len(normalized.split())
        total_words += wc
        manifest[fname] = {
            "extracted_file": out_fname,
            "raw_sha256": file_hash,
            "raw_size_bytes": len(raw_bytes),
            "normalized_char_length": len(normalized),
            "word_count": wc
        }
        print(f"  Processed {fname} -> {out_fname} ({wc:,} words, {len(normalized):,} chars)")
        
    print(f"\nSuccessfully extracted {len(raw_files)} documents: {total_words:,} total clean words.")
    return manifest

if __name__ == "__main__":
    run_extraction()
