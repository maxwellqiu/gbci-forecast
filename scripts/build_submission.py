"""Build the PLOS ONE submission files from paper/manuscript.md and outputs/.

Writes into submission/ (git-ignored):
  Manuscript.docx  title page, line numbers, page numbers; tables in the text; figures not
                   embedded (captions only); drafting notes and source notes removed
  Fig1.tif ...     figures in order of first citation, RGB, LZW, 300 dpi, checked against
                   the PLOS size limits (789-2250 px wide, at most 2625 px high)
  Cover_Letter.docx
  S1_File.docx     development log of the proposed model
  S1_Table.xlsx .. supporting tables, one sheet per source table

Usage: python scripts/build_submission.py   (needs pandoc and openpyxl)
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "submission"
DPI = 300
MIN_W, MAX_W, MAX_H = 789, 2250, 2625
ABSTRACT_MAX_WORDS = 300

T = ROOT / "outputs"
R = T / "rev1"
W20, W30 = R / "who/W20", R / "who/W30"
L20, L30 = R / "who_L1/W20", R / "who_L1/W30"


def _per_fit(stem: str) -> dict:
    """One sheet per revision-stage fit (5 backtest origins and the projection), W = 20 and 30."""
    out = {}
    for w, d in (("W20", W20), ("W30", W30)):
        for o in (2004, 2006, 2008, 2010, 2012):
            out[f"{w}_{stem}_o{o}"] = d / f"{stem}_o{o}.csv"
    return out


S_TABLES = {
    "S1_Table": {
        "who_retro_scores": T / "who/tables/T9_retro_scores.csv",
        "who_retro_calibration": T / "who/tables/T9b_retro_calibration.csv",
        "gbd_retro_scores": T / "gbd/tables/T9_retro_scores.csv",
        "gbd_retro_calibration": T / "gbd/tables/T9b_retro_calibration.csv",
        "who_skill_W20": W20 / "skill_evaluate.csv",
        "who_skill_W30": W30 / "skill_evaluate.csv",
    },
    "S2_Table": {
        "who_backtest": T / "who/bayes_diagnostics.csv",
        "who_projection": T / "who/bayes_diagnostics_project.csv",
        "gbd_backtest": T / "gbd/bayes_diagnostics.csv",
        "gbd_projection": T / "gbd/bayes_diagnostics_project.csv",
        "eurostat_backtest": T / "eurostat/bayes_diagnostics.csv",
        "cross_same_model": T / "cross/bayes_diagnostics_cross.csv",
        **{k.replace("ladder", "escalation"): v for k, v in _per_fit("ladder").items()},
        **{k.replace("diag_rank", "rank"): v for k, v in _per_fit("diag_rank").items()},
        "W20_escalation_projection": R / "who/W20/ladder_project.csv",
        "W30_escalation_projection": R / "who/W30/ladder_project.csv",
        "W20_rank_projection_L1": L20 / "diag_rank_project.csv",
        "W30_rank_projection_L1": L30 / "diag_rank_project.csv",
        "W20_rank_projection_L3": W20 / "diag_rank_project.csv",
        "W30_rank_projection_L3": W30 / "diag_rank_project.csv",
    },
    "S3_Table": {
        "who_main": L20 / "T3_assessment_project.csv",
        "data_quality": L20 / "data_quality.csv",
    },
    "S4_Table": {
        "agreement_main": L20 / "T3b_agreement_agreement.csv",
        "original_fit": T / "who/tables/T3_assessment_main.csv",
        "window_30": L30 / "T3_assessment_project.csv",
        "second_best": T / "who/tables/T3_assessment_second_best.csv",
        "pre2020": T / "who/tables/T3_assessment_pre2020.csv",
        "covid_interp": T / "who/tables/T3_assessment_covid_interp.csv",
        "nofill": T / "who/tables/T3_assessment_nofill.csv",
        "agreement_original": T / "who/tables/T3b_sensitivity_agreement.csv",
        "prereg_main": T / "who/tables/T3_assessment_preregistered.csv",
        "prereg_pre2020": T / "who/tables/T3_preregistered_pre2020.csv",
        "prereg_covid_interp": T / "who/tables/T3_preregistered_covid_interp.csv",
        "prereg_nofill": T / "who/tables/T3_preregistered_nofill.csv",
        "prereg_agreement": T / "who/tables/T3b_preregistered_agreement.csv",
    },
    "S5_Table": {
        "seed_sensitivity": T / "who/tables/T3_bayes_seed_sensitivity.csv",
        "seed_counts": T / "who/tables/T3_bayes_seed_sensitivity_counts.csv",
        "longchain": T / "who/tables/T3_bayes_longchain.csv",
        "longchain_counts": T / "who/tables/T3_bayes_longchain_counts.csv",
        "derived_rhat": T / "who/tables/T3_bayes_derived_rhat.csv",
        "level3_W20": W20 / "T3_assessment_project.csv",
        "level3_W30": W30 / "T3_assessment_project.csv",
        "derived_rank_L1_W20": L20 / "derived_project.csv",
        "derived_rank_L3_W20": W20 / "derived_project.csv",
    },
    "S6_Table": {
        "who_required_decline": L20 / "T8_required_decline_decline.csv",
        "gbd_required_decline": T / "gbd/tables/T8_required_decline.csv",
    },
    "S7_Table": {
        "W20_test_origins": W20 / "accuracy_test_accuracy.csv",
        "W20_all_origins": W20 / "accuracy_all_accuracy.csv",
        "W20_all_origins_candidates": W20 / "accuracy_all_cands_accuracy.csv",
        "W30_test_origins": W30 / "accuracy_test_accuracy.csv",
    },
    "S8_Table": {
        "prespecified_dm_vs_ensemble": T / "who/tables/T2_dm.csv",
        "original_dm_bayes_all_origins": T / "who/tables/T2b_dm_bayes.csv",
        "W20_dm_tests": W20 / "dm_test_evaluate.csv",
        "W20_takeover_refits": W20 / "takeover_bayes_ladder_evaluate.csv",
        "W20_takeover_original": W20 / "takeover_bayes_evaluate.csv",
        "W30_dm_tests": W30 / "dm_test_evaluate.csv",
        "W30_takeover_refits": W30 / "takeover_bayes_ladder_evaluate.csv",
        "W20_test_h10_scores": W20 / "scores_test_h10_evaluate.csv",
        "W30_test_h10_scores": W30 / "scores_test_h10_evaluate.csv",
    },
}

SOURCE_NOTE = re.compile(r"[ \t]*\[(?:who|gbd|eurostat|cross)\b[^\]@]*\]")
CHECK_NOTE = re.compile(r"[ \t]*\[CHECK.*?\]", re.S)
COMMENT = re.compile(r"<!--.*?-->\n?", re.S)
SI_PATH = re.compile(r"\s*\([^()]*`[^()]*\)", re.S)
FIG_SOURCE = re.compile(r"\*\*Fig (\d+)\..*?<!-- (\S+\.png) -->", re.S)


def figure_sources(md: str) -> dict[int, Path]:
    figs = {int(n): ROOT / p for n, p in FIG_SOURCE.findall(md)}
    if sorted(figs) != list(range(1, len(figs) + 1)):
        sys.exit(f"figure numbers not consecutive: {sorted(figs)}")
    return figs


def clean_markdown(md: str) -> str:
    head, sep, body = md.partition("\n---\n")
    head = "\n".join(line for line in head.splitlines()
                     if not line.startswith(("author:", "status:", "short-title:")))
    body = COMMENT.sub("", body)
    body = CHECK_NOTE.sub("", body)
    body = SOURCE_NOTE.sub("", body)
    pre, si, post = body.partition("# Supporting information")
    si_body, refs, rest = post.partition("# References")
    body = pre + si + SI_PATH.sub("", si_body) + refs + rest
    body = re.sub(r"\n{3,}", "\n\n", body)
    for bad in ("[CHECK", "outputs/", "[who", "[gbd", "<!--"):
        if bad in body.split("# References")[0]:
            sys.exit(f"left-over drafting text: {bad!r}")
    return head + sep + body


def abstract_words(md: str) -> int:
    m = re.search(r"^# Abstract\n(.*?)^# ", md, re.S | re.M)
    return len(m.group(1).split()) if m else 0


SECT_EXTRA = ('<w:footerReference w:type="default" r:id="rIdPlosFooter"/>',
              '<w:lnNumType w:countBy="1" w:restart="continuous"/>')
FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
          '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r>'
          '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


def add_line_and_page_numbers(docx: Path) -> None:
    """Continuous line numbers and a centred page number in the footer."""
    tmp = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                xml = data.decode()
                sect = re.search(r"<w:sectPr\b[^>]*>(.*?)</w:sectPr>", xml, re.S)
                if not sect:
                    xml = xml.replace("</w:body>", "<w:sectPr></w:sectPr></w:body>")
                    sect = re.search(r"<w:sectPr\b[^>]*>(.*?)</w:sectPr>", xml, re.S)
                inner = re.sub(r"<w:footerReference[^>]*/>|<w:lnNumType[^>]*/>", "",
                               sect.group(1))
                # schema order: footerReference first, lnNumType after pgMar
                inner = SECT_EXTRA[0] + inner
                if "<w:pgMar" not in inner:  # US Letter, 1-inch margins
                    inner += ('<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" '
                              'w:right="1440" w:bottom="1440" w:left="1440" w:header="720" '
                              'w:footer="720" w:gutter="0"/>')
                inner = re.sub(r"(<w:pgMar[^>]*/>)", r"\1" + SECT_EXTRA[1], inner, count=1)
                xml = xml[:sect.start(1)] + inner + xml[sect.end(1):]
                xml = keep_captions_with_tables(xml)
                if "xmlns:r=" not in xml[:2000]:
                    sys.exit("document.xml lacks the r namespace")
                data = xml.encode()
            elif item.filename == "word/_rels/document.xml.rels":
                data = data.decode().replace(
                    "</Relationships>",
                    '<Relationship Id="rIdPlosFooter" Type="http://schemas.openxmlformats.org/'
                    'officeDocument/2006/relationships/footer" Target="plosfooter.xml"/>'
                    "</Relationships>").encode()
            elif item.filename == "[Content_Types].xml":
                data = data.decode().replace(
                    "</Types>",
                    '<Override PartName="/word/plosfooter.xml" ContentType="application/'
                    'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>'
                ).encode()
            zout.writestr(item, data)
        zout.writestr("word/plosfooter.xml", FOOTER)
    tmp.replace(docx)


def write_figures(figs: dict[int, Path]) -> list[str]:
    report = []
    for n, src in sorted(figs.items()):
        im = Image.open(src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        w, h = im.size
        if not (MIN_W <= w <= MAX_W and h <= MAX_H):
            sys.exit(f"Fig {n} ({src.name}) is {w} x {h} px, outside the PLOS limits")
        dst = OUT / f"Fig{n}.tif"
        im.save(dst, compression="tiff_lzw", dpi=(DPI, DPI))
        report.append(f"Fig{n}.tif  {w} x {h} px  <- {src.relative_to(ROOT)}")
    return report


def write_s_tables() -> list[str]:
    report = []
    for name, sheets in S_TABLES.items():
        dst = OUT / f"{name}.xlsx"
        with pd.ExcelWriter(dst, engine="openpyxl") as xw:
            for sheet, src in sheets.items():
                if not src.exists():
                    sys.exit(f"{name}: missing {src.relative_to(ROOT)}")
                pd.read_csv(src).to_excel(xw, sheet_name=sheet[:31], index=False)
        report.append(f"{name}.xlsx  {len(sheets)} sheets")
    return report


PLOS_FONT = '<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Arial" w:cs="Arial"/>'
# (style id, size in half-points, bold, left-aligned) for the styles pandoc uses
PLOS_STYLES = {"Title": (36, True), "Heading1": (32, True), "Heading2": (28, True),
               "Heading3": (24, True)}


def plos_reference_doc(dst: Path) -> Path:
    """Pandoc's default reference.docx restyled for PLOS ONE: Arial 12 pt, double-spaced
    text, black bold left-aligned headings, single-spaced table cells."""
    raw = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                         check=True, capture_output=True).stdout
    tmp = dst.with_suffix(".raw")
    tmp.write_bytes(raw)
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                x = data.decode()
                x = re.sub(r"(<w:rPrDefault>\s*<w:rPr>\s*)<w:rFonts[^>]*/>", r"\1" + PLOS_FONT, x)
                x = re.sub(r"(<w:pPrDefault>\s*<w:pPr>\s*)<w:spacing[^>]*/>",
                           r'\1<w:spacing w:after="0" w:line="480" w:lineRule="auto"/>', x)
                for sid, (sz, bold) in PLOS_STYLES.items():
                    m = re.search(rf'<w:style [^>]*w:styleId="{sid}".*?</w:style>', x, re.S)
                    s = m.group(0)
                    s = re.sub(r"<w:rFonts[^>]*/>|<w:color[^>]*/>|<w:jc [^>]*/>", "", s)
                    s = re.sub(r'<w:sz w:val="\d+"\s*/>', f'<w:sz w:val="{sz}"/>', s)
                    s = re.sub(r'<w:szCs w:val="\d+"\s*/>', f'<w:szCs w:val="{sz}"/>', s)
                    if sid != "Title":  # the title keeps single spacing
                        s = re.sub(r'(<w:spacing [^>]*?)w:line="\d+" w:lineRule="auto"', r"\1", s)
                    if bold:
                        s = s.replace("<w:rPr>", "<w:rPr><w:b/><w:bCs/>", 1)
                    x = x[:m.start()] + s + x[m.end():]
                # table cells (pandoc's Compact style): single-spaced Arial 10 pt
                x = re.sub(r'(w:styleId="Compact".*?<w:spacing w:before="36" w:after="36")'
                           r'(\s*/>\s*</w:pPr>)',
                           r'\1 w:line="240" w:lineRule="auto"\2<w:rPr>' + PLOS_FONT +
                           '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>',
                           x, count=1, flags=re.S)
                if 'w:line="240" w:lineRule="auto"' not in x or "accent1" in x.split(
                        'w:styleId="Heading4"')[0].split('w:styleId="Heading1"')[1]:
                    sys.exit("could not restyle the reference docx")
                data = x.encode()
            elif item.filename == "word/theme/theme1.xml":  # theme fonts -> Arial
                data = re.sub(rb'<a:latin typeface="[^"]*"', b'<a:latin typeface="Arial"', data)
            zout.writestr(item, data)
    tmp.unlink()
    return dst


def keep_captions_with_tables(xml: str) -> str:
    """Keep the paragraph before each table (its caption) on the same page as the table,
    and let Word size the columns to their contents."""
    for m in reversed(list(re.finditer(r"<w:tbl>", xml))):
        start = max(xml.rfind("<w:p>", 0, m.start()), xml.rfind("<w:p ", 0, m.start()))
        ppr = xml.find("<w:pPr>", start, m.start())
        if ppr == -1:
            sys.exit("table without a caption paragraph before it")
        ppr += len("<w:pPr>")
        style = re.match(r"<w:pStyle [^>]*/>", xml[ppr:])  # schema: pStyle comes first
        if style:
            ppr += style.end()
        xml = xml[:ppr] + "<w:keepNext/><w:keepLines/>" + xml[ppr:]
    return xml.replace('<w:tblLayout w:type="fixed" />', '<w:tblLayout w:type="autofit" />')


def pandoc(src: Path, dst: Path, *extra: str) -> None:
    subprocess.run(["pandoc", str(src), "-o", str(dst), *extra], check=True, cwd=PAPER)


def main() -> None:
    if shutil.which("pandoc") is None:
        sys.exit("pandoc not found")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    md = (PAPER / "manuscript.md").read_text()
    figs = figure_sources(md)
    clean = clean_markdown(md)
    words = abstract_words(clean)
    if words > ABSTRACT_MAX_WORDS:
        sys.exit(f"abstract has {words} words (limit {ABSTRACT_MAX_WORDS})")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "manuscript.md"
        src.write_text(clean)
        doc = OUT / "Manuscript.docx"
        pandoc(src, doc, "--citeproc", "--bibliography", str(PAPER / "references.bib"),
               "--csl", str(PAPER / "plos.csl"),
               "--reference-doc", str(plos_reference_doc(Path(td) / "plos_ref.docx")))
    add_line_and_page_numbers(doc)
    lines = [f"Manuscript.docx  abstract {words} words"]
    lines += write_figures(figs)
    pandoc(PAPER / "cover_letter.md", OUT / "Cover_Letter.docx")
    undated = "[DATE]" in (PAPER / "cover_letter.md").read_text()
    lines.append("Cover_Letter.docx  <- paper/cover_letter.md"
                 + (" (fill in the date first)" if undated else ""))
    pandoc(ROOT / "docs/bayes-dev-log.md", OUT / "S1_File.docx")
    lines.append("S1_File.docx  <- docs/bayes-dev-log.md")
    pandoc(PAPER / "S2_File.md", OUT / "S2_File.docx")
    lines.append("S2_File.docx  <- paper/S2_File.md")
    lines += write_s_tables()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
