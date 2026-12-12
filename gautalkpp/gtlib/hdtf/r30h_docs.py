#!/usr/bin/env python3
"""r30 Stage-H frozen-document check (standard library only; review STAGEH_COMPLETE_code M8, ops record R30_OPS_H3).  The md5 table of the Stage-H documents
(constants read by r30h_data); nothing is checked here."""
from gtlib import paths as _gtpaths
import hashlib
from pathlib import Path
C30 = Path(_gtpaths.src('J/r30_hdtf'))
DOCS = (('criterion', 'R30_CRITERION.md', 'b7f606a2b74731d707e8cbf10bf3cef9'),           # criterion (Stage 0 / Stage H common protocol)
        ('addendum_h', 'R30_ADDENDUM_H_USER.md', '6f42f4c2d2546c74df81635c54c81ad1'),      # r30.H.USER
        ('impl', 'R30_STAGEH_IMPL.md', '164d5d83df8929f0698e914d989cacde'),               # r30.H.IMPL
        ('addendum_s1', 'R30_ADDENDUM_H_S1.md', 'c9dfb9e4e43ba69d83a44f6770a89164'),       # r30.H.S1
        ('addendum_s2', 'R30_ADDENDUM_H_S2.md', '4daf4ca64abdcededc50a0db8e02cbca'))       # r30.H.S2 (policy addendum)
MD5 = {k: m for k, _, m in DOCS}; FILE = {k: C30 / f for k, f, _ in DOCS}


def fmd5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()

