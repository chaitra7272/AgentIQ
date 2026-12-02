"""Create a concise PDF pointer to the changes made by the cleaning pipeline."""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_change_report_pdf(filename, before, after, report):
    """Return a small PDF summarizing row, dtype, whitespace, and null-fill changes."""
    output = BytesIO()
    doc = SimpleDocTemplate(
        output, pagesize=letter, rightMargin=0.65 * inch,
        leftMargin=0.65 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch,
        title='AgentIQ cleaning change report', author='AgentIQ',
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='SmallNote', parent=styles['BodyText'], fontSize=8, leading=11, textColor=colors.HexColor('#526174')))
    styles.add(ParagraphStyle(name='Cell', parent=styles['BodyText'], fontSize=8, leading=10, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name='HeaderCell', parent=styles['Cell'], fontName='Helvetica-Bold', textColor=colors.white))

    def cell(value):
        return Paragraph(escape(str(value)), styles['Cell'])

    story = [
        Paragraph('AgentIQ - Cleaning change report', styles['Title']),
        Paragraph(f'Source file: {escape(filename)}', styles['BodyText']),
        Spacer(1, 8),
        Paragraph('What changed', styles['Heading2']),
        Paragraph(
            f'Rows: {len(before)} before -> {len(after)} after '
            f'({len(before) - len(after)} row(s) removed).', styles['BodyText']),
        Spacer(1, 8),
    ]

    changes = []
    empty_rows = int(report.get('empty_rows_removed', 0))
    duplicate_rows = int(report.get('duplicates_removed', 0))
    trimmed_values = int(report.get('trimmed_values', 0))
    if empty_rows:
        changes.append(['Rows', 'Removed fully empty rows', empty_rows])
    if duplicate_rows:
        changes.append(['Rows', 'Removed duplicate rows', duplicate_rows])
    if trimmed_values:
        trimmed = ', '.join(f'{column} ({count})' for column, count in report.get('trimmed_by_column', {}).items())
        changes.append(['Text', 'Trimmed leading/trailing spaces', f'{trimmed_values} value(s): {trimmed}'])
    for column, types in report.get('converted_dtypes', {}).items():
        changes.append(['Dtype conversion', column, f'{types["before"]} -> {types["after"]}'])
    for column, fill in report.get('imputation_methods', {}).items():
        value = fill.get('value')
        rendered_value = f'{value:g}' if isinstance(value, (float, int)) else value
        changes.append(['Null fill', column, f'{fill["method"]}; {fill["count"]} value(s) filled with {rendered_value}'])

    if changes:
        table_data = [[Paragraph(label, styles['HeaderCell']) for label in ('Change type', 'Field / operation', 'Result')]]
        table_data.extend([[cell(v) for v in row] for row in changes])
        table = Table(table_data, colWidths=[1.15 * inch, 2.0 * inch, 3.75 * inch], repeatRows=1, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#17324D')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F1F5F9')]),
            ('LINEBELOW', (0, 0), (-1, 0), 0.7, colors.HexColor('#2A6F97')),
            ('LINEBELOW', (0, 1), (-1, -1), 0.25, colors.HexColor('#D7DFE8')),
            ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
    else:
        story.append(Paragraph('No row, dtype, whitespace, or null-fill changes were recorded.', styles['BodyText']))

    story.extend([Spacer(1, 12), Paragraph('Review notes', styles['Heading2'])])
    outliers = report.get('outliers', {})
    if outliers:
        outlier_note = ', '.join(f'{escape(str(column))}: {count}' for column, count in outliers.items())
        story.append(Paragraph('Outliers were measured with the IQR rule and reported, not removed: ' + outlier_note + '.', styles['SmallNote']))
    else:
        story.append(Paragraph('Numeric outliers were checked with the IQR rule and none were flagged. Outliers are not removed by this pipeline.', styles['SmallNote']))
    story.append(Paragraph('This report is a change summary. It does not contain the cleaned records.', styles['SmallNote']))
    doc.build(story)
    return output.getvalue()
