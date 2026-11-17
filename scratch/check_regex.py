import re

text = "user\nWrite a quicksort function in Python."

pat = re.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
matches = [m.group() for m in pat.finditer(text)]
print("Tokens matched:", matches)
