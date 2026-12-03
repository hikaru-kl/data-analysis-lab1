"""Сборка датасета из официальной выгрузки CVE List V5 (CVEProject/cvelistV5) + CISA KEV."""
import zipfile, json, re, sys
import pandas as pd
from multiprocessing import Pool

# https://github.com/CVEProject/cvelistV5/releases
ZIP = './data/cves.zip'

# технологический стек по тексту вендор/продукт/описание
STACK_RULES = [
 ('WordPress/CMS plugin', r'wordpress|wp-|woocommerce|drupal|joomla|elementor|\bplugin\b'),
 ('Linux kernel',         r'linux kernel|\bkernel\b'),
 ('Windows/Microsoft',    r'microsoft|windows|\.net framework|sharepoint|exchange server'),
 ('Web browser',          r'chrome|chromium|firefox|safari|webkit|edge\b|browser'),
 ('Java ecosystem',       r'\bjava\b|spring|tomcat|jenkins|apache struts|maven|jdk|\bjvm\b|log4j'),
 ('PHP',                  r'\bphp\b|laravel|symfony|phpmyadmin|codeigniter'),
 ('Python',               r'\bpython\b|django|flask|pypi|\bpip\b|tensorflow|pytorch'),
 ('JavaScript/Node.js',   r'node\.?js|\bnpm\b|javascript|\breact\b|angular|express|\bvue\b|electron'),
 ('Go/Rust',              r'\bgolang\b|\bgo module|\brust\b|\bcargo\b|crates\.io'),
 ('Network device/IoT',   r'router|firmware|camera|\biot\b|tp-link|d-link|netgear|tenda|zyxel|cisco|fortinet|ubiquiti|juniper|palo alto'),
 ('Mobile (Android/iOS)', r'android|\bios\b|iphone|ipados|mobile app'),
 ('Database',             r'mysql|postgres|oracle database|mongodb|redis|sqlite|mariadb|database'),
 ('Cloud/Container',      r'docker|kubernetes|\bk8s\b|openshift|aws|azure|cloud|terraform'),
 ('AI/ML',                r'\bllm\b|langchain|ollama|\bmodel\b.*\bai\b|machine learning|huggingface'),
]
STACK_RE = [(n, re.compile(p, re.I)) for n, p in STACK_RULES]

def stack_of(text):
    for n, r in STACK_RE:
        if r.search(text): return n
    return 'Other'


LV = {'N': 'NONE', 'L': 'LOW', 'H': 'HIGH'}
AVM = {'N': 'NETWORK', 'A': 'ADJACENT', 'L': 'LOCAL', 'P': 'PHYSICAL'}
def vec(cv):
    """Метрики CVSS: из явных полей, а если их нет — из vectorString (часть CNA публикует только строку вектора)."""
    out = dict(av=None, ac=None, pr=None, ui=None, c=None, i=None, a=None)
    if not cv: return out
    p = {}
    for t in (cv.get('vectorString') or '').split('/')[1:]:
        if ':' in t:
            k, v = t.split(':', 1); p[k] = v
    ver = str(cv.get('version', ''))
    av = cv.get('attackVector') or AVM.get(p.get('AV'))
    out['av'] = 'ADJACENT' if av == 'ADJACENT_NETWORK' else av
    out['ac'] = cv.get('attackComplexity') or LV.get(p.get('AC'))
    out['pr'] = cv.get('privilegesRequired') or LV.get(p.get('PR'))
    ui = p.get('UI')
    ui_map = {'N': 'NONE', 'R': 'REQUIRED'} if ver.startswith('3') else {'N': 'NONE', 'P': 'PASSIVE', 'A': 'ACTIVE'}
    out['ui'] = cv.get('userInteraction') or ui_map.get(ui)
    out['c'] = cv.get('confidentialityImpact') or cv.get('vulnConfidentialityImpact') or LV.get(p.get('C') or p.get('VC'))
    out['i'] = cv.get('integrityImpact') or cv.get('vulnIntegrityImpact') or LV.get(p.get('I') or p.get('VI'))
    out['a'] = cv.get('availabilityImpact') or cv.get('vulnAvailabilityImpact') or LV.get(p.get('A') or p.get('VA'))
    return out

def sev_band(x):
    if x is None: return None
    return 'NONE' if x == 0 else 'LOW' if x < 4 else 'MEDIUM' if x < 7 else 'HIGH' if x < 9 else 'CRITICAL'

def parse(name):
    try:
        d = json.load(zipfile.ZipFile(ZIP).open(name)) if False else None
    except Exception:
        pass

_z = None
def worker(names):
    global _z
    if _z is None: _z = zipfile.ZipFile(ZIP)
    out = []
    for n in names:
        try:
            d = json.loads(_z.read(n))
        except Exception:
            continue
        m = d.get('cveMetadata', {})
        if m.get('state') != 'PUBLISHED': continue
        c = d.get('containers', {}).get('cna', {})
        adps = d.get('containers', {}).get('adp', [])
        # CVSS: CNA, затем ADP
        cv = None
        for cont in [c] + adps:
            for mt in cont.get('metrics', []):
                for k in ('cvssV4_0', 'cvssV3_1', 'cvssV3_0'):
                    if k in mt:
                        cv = mt[k]; break
                if cv: break
            if cv: break
        vv = vec(cv)
        aff = c.get('affected', []) or []
        a0 = aff[0] if aff else {}
        vendor = (a0.get('vendor') or '').strip()
        product = (a0.get('product') or '').strip()
        nver = sum(len(a.get('versions', []) or []) for a in aff)
        cwe = None; ncwe = 0
        for pt in c.get('problemTypes', []) or []:
            for ds in pt.get('descriptions', []) or []:
                if ds.get('cweId'):
                    ncwe += 1
                    if cwe is None: cwe = ds['cweId']
        desc = ''
        for ds in c.get('descriptions', []) or []:
            if ds.get('lang', '').startswith('en'):
                desc = ds.get('value', ''); break
        refs = c.get('references', []) or []
        tags = {t for r in refs for t in r.get('tags', []) or []}
        kev_ssvc = None
        for a in adps:
            for mt in a.get('metrics', []):
                o = mt.get('other', {})
                if o.get('type') == 'ssvc':
                    for opt in o['content'].get('options', []):
                        if 'Exploitation' in opt: kev_ssvc = opt['Exploitation']
        text = ' '.join([vendor, product, a0.get('packageName', '') or '', a0.get('repo', '') or '', c.get('title', '') or '', desc[:300]])
        out.append(dict(
            cve_id=m.get('cveId'),
            date_reserved=m.get('dateReserved'), date_published=m.get('datePublished'),
            assigner=m.get('assignerShortName'),
            vendor=vendor, product=product,
            n_affected_entries=len(aff), n_version_ranges=nver,
            cwe_id=cwe, n_cwe=ncwe,
            cvss_version=cv.get('version') if cv else None,
            cvss_score=cv.get('baseScore') if cv else None,
            severity=((cv.get('baseSeverity') or sev_band(cv.get('baseScore'))) if cv else None),
            attack_vector=vv['av'],
            attack_complexity=vv['ac'],
            privileges_required=vv['pr'],
            user_interaction=vv['ui'],
            conf_impact=vv['c'],
            integ_impact=vv['i'],
            avail_impact=vv['a'],
            n_references=len(refs),
            has_patch_ref=int('patch' in tags), has_exploit_ref=int('exploit' in tags),
            has_vendor_advisory=int('vendor-advisory' in tags),
            desc_length=len(desc), title_len=len(c.get('title', '') or ''),
            ssvc_exploitation=kev_ssvc,
            tech_stack=stack_of(text),
        ))
    return out

if __name__ == '__main__':
    z = zipfile.ZipFile(ZIP)
    names = [n for n in z.namelist() if n.endswith('.json') and '/CVE-' in n]
    chunks = [names[i:i+2000] for i in range(0, len(names), 2000)]
    rows = []
    with Pool(4) as p:
        for i, r in enumerate(p.imap_unordered(worker, chunks)):
            rows += r
            if i % 20 == 0: print(i, len(chunks), len(rows), flush=True)
    df = pd.DataFrame(rows)
    df['date_published'] = pd.to_datetime(df['date_published'], utc=True, errors='coerce').dt.tz_localize(None)
    df['date_reserved'] = pd.to_datetime(df['date_reserved'], utc=True, errors='coerce').dt.tz_localize(None)
    df['year'] = df['date_published'].dt.year
    df['days_reserved_to_published'] = (df['date_published'] - df['date_reserved']).dt.days
    
    # https://github.com/cisagov/kev-data/blob/develop/known_exploited_vulnerabilities.csv
    kev = pd.read_csv('./data/known_exploited_vulnerabilities.csv')
    df['in_kev'] = df['cve_id'].isin(set(kev['cveID'])).astype(int)
    df = df.sort_values('cve_id').reset_index(drop=True)
    df.to_csv('./cve_dataset.csv', index=False)
    print(df.shape)
