import re
# Permit only punctuation, Russian capitalization and limited hesitation removal.
def signature(s):
 s=re.sub(r'(?i)(?:^|(?<=[,.!?]))\s*(?:как бы|типа|короче)(?=\s*,)', ' ', s)
 s=re.sub(r'(?i)\b(?:э+м+|э{2,}|ну|ммм+)\b',' ',s)
 s=re.sub(r'(?i)(^|[.!?]\s+)о,\s+',r'\1',s)
 s=re.sub(r'(?i)\b(я|мы|он|она|давай|это)\s*,?\s+\1\b',r'\1',s)
 return re.findall(r'\d+(?:[.,:]\d+)*|[\w]+|[^\s.,!?]',re.sub('[А-ЯЁ]',lambda m:m[0].lower(),s))
def safe(a,b):
 if not b or signature(a)!=signature(b):return False
 for pat in (r'`[^`]*`|«[^»]*»|"[^"]*"',r'https?://\S+|\b[\w/-]+(?:\.[\w/-]+)+\b',r'[-+−]?\d+(?:[.,:]\d+)*%?',r'[\w-]+@[\w.-]+',r'\n+'):
  if re.findall(pat,a)!=re.findall(pat,b):return False
 if a.count('?')>b.count('?') or (b.count('?')>a.count('?') and not re.search(r'(?i)\b(как|кто|почему|зачем|где|сколько|ли|можно|что|когда|какой|какая)\b',a)):return False
 if re.search(r'(?i)\b(нет|да|не|нельзя|ни|только|без|кроме)\b',a):
  for x in (r'(?i)\b(?:не|ни|нет|да|только|нельзя|без|кроме)\b[.,!?]*',):
   if re.findall(x,a.lower())!=re.findall(x,b.lower()):return False
 if a.count(',')>b.count(',') and not re.search(r'(?i)\b(эм|ну|как бы|короче|типа|о|я, я)\b',a):return False
 return True
def checked(a,b):
 if not safe(a,b):return a
 if re.match(r'(?i)^(?:короче|ну|типа),\s+[а-яё]',b):
  b=re.sub(r'(?i)^(?:короче|ну|типа),\s+([а-яё])',lambda m:m[1].upper(),b)
 if re.match(r'(?i)^(как|почему|зачем|где|сколько|когда|можно ли|можем|можно|стоит ли|есть ли)\b',b) and b[-1].isalnum() and not re.search('[.!?]',b):b+='?'
 return b
