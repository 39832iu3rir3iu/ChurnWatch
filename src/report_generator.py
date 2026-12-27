
from io import BytesIO
from datetime import datetime
import html

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def is_missing(value):
    """Safely check scalar missing values."""
    try:
        result = pd.isna(value)
        return bool(result) if isinstance(result, (bool, type(pd.NA))) else False
    except (TypeError, ValueError):
        return False


def safe_text(value):
    """Escape values before adding them to ReportLab Paragraphs."""
    if is_missing(value):
        return "Missing"
    return html.escape(str(value))


def format_number(value):
    try:
        if is_missing(value):
            return "N/A"
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def normalize_label(value):
    if is_missing(value):
        return None
    return str(value).strip().casefold()


def create_table(data, col_widths=None):
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EAF0F6")])
    ]))
    return table


def calculate_target_metrics(df, target_column, positive_label):
    """Calculate metrics only for a confirmed binary target."""
    if not target_column or target_column not in df.columns:
        return None

    if positive_label is None:
        return None

    target = df[target_column].map(normalize_label)
    target = target.dropna()

    classes = target.unique().tolist()
    positive_value = normalize_label(positive_label)

    if len(classes) != 2 or positive_value not in classes:
        return None

    positive_count = int((target == positive_value).sum())
    total_labelled = len(target)

    return {
        "total_labelled": total_labelled,
        "positive_count": positive_count,
        "negative_count": total_labelled - positive_count,
        "positive_rate": positive_count / total_labelled * 100,
        "class_counts": target.value_counts().to_dict()
    }


def generate_business_report(df, config=None):
    """Generate a universal business analytics PDF."""

    if not isinstance(df, pd.DataFrame):
        raise ValueError("A valid pandas DataFrame is required.")

    if df.empty:
        raise ValueError("No dataset records available for report generation.")

    config = config or {}
    data = df.copy()

    dataset_name = config.get("dataset_name", "Active Dataset")
    target_column = config.get("target_column")
    positive_label = config.get("positive_label")
    id_column = config.get("id_column")
    financial_column = config.get("financial_column")
    duration_column = config.get("duration_column")
    category_column = config.get("category_column")

    has_target = (
        config.get("has_churn_target", False)
        and target_column in data.columns
        and positive_label is not None
    )

    target_metrics = (
        calculate_target_metrics(data, target_column, positive_label)
        if has_target else None
    )

    # Exclude internal analysis columns from report statistics.
    internal_columns = [
        col for col in data.columns
        if str(col).startswith("_")
    ]

    report_data = data.drop(
        columns=internal_columns,
        errors="ignore"
    )

    total_records = len(report_data)
    total_columns = len(report_data.columns)
    missing_cells = int(report_data.isna().sum().sum())
    total_cells = total_records * total_columns

    completeness = (
        (1 - missing_cells / total_cells) * 100
        if total_cells else 0
    )

    duplicate_records = int(report_data.duplicated().sum())

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=23,
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=15,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Heading3"],
        alignment=TA_CENTER,
        fontSize=12,
        spaceAfter=12
    )

    normal_style = styles["BodyText"]

    small_style = ParagraphStyle(
        "SmallText",
        parent=normal_style,
        fontSize=8,
        leading=11
    )

    elements = []

    # TITLE
    elements.append(Paragraph("ChurnWatch", title_style))
    elements.append(
        Paragraph("Business Intelligence & Analytics Report", subtitle_style)
    )
    elements.append(
        Paragraph(f"<b>Dataset:</b> {safe_text(dataset_name)}", normal_style)
    )
    elements.append(
        Paragraph(
            f"<b>Report Generated:</b> "
            f"{datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            normal_style
        )
    )
    elements.append(Spacer(1, 18))

    # EXECUTIVE SUMMARY
    elements.append(Paragraph("1. Executive Summary", heading_style))

    summary = (
        f"This report analyzes <b>{total_records:,}</b> records "
        f"across <b>{total_columns:,}</b> columns. "
        f"The dataset contains <b>{missing_cells:,}</b> missing cells, "
        f"a completeness rate of <b>{completeness:.2f}%</b>, "
        f"and <b>{duplicate_records:,}</b> exact duplicate rows."
    )

    elements.append(Paragraph(summary, normal_style))

    if target_metrics:
        elements.append(Paragraph(
            f"The configured target is <b>{safe_text(target_column)}</b>. "
            f"The positive class is <b>{safe_text(positive_label)}</b>, "
            f"representing <b>{target_metrics['positive_rate']:.2f}%</b> "
            f"of labelled records.",
            normal_style
        ))
    else:
        elements.append(Paragraph(
            "No confirmed binary churn, attrition or dropout target is "
            "configured. Target-specific metrics are therefore unavailable.",
            normal_style
        ))

    elements.append(Spacer(1, 12))

    # DATASET OVERVIEW
    elements.append(Paragraph("2. Dataset Overview", heading_style))

    overview = [
        ["Metric", "Value"],
        ["Total Records", f"{total_records:,}"],
        ["Total Columns", f"{total_columns:,}"],
        ["Missing Cells", f"{missing_cells:,}"],
        ["Data Completeness", f"{completeness:.2f}%"],
        ["Exact Duplicate Rows", f"{duplicate_records:,}"]
    ]

    if target_metrics:
        overview.extend([
            ["Positive Target Records", f"{target_metrics['positive_count']:,}"],
            ["Negative Target Records", f"{target_metrics['negative_count']:,}"],
            ["Positive Target Rate", f"{target_metrics['positive_rate']:.2f}%"]
        ])

    elements.append(create_table(overview, [260, 180]))

    # MAPPED BUSINESS FIELDS
    elements.append(Paragraph("3. Configured Business Fields", heading_style))

    mapped_fields = [
        ["Field Type", "Mapped Column"],
        ["Record Identifier", safe_text(id_column) if id_column in data.columns else "Not configured"],
        ["Category", safe_text(category_column) if category_column in data.columns else "Not configured"],
        ["Financial", safe_text(financial_column) if financial_column in data.columns else "Not configured"],
        ["Duration", safe_text(duration_column) if duration_column in data.columns else "Not configured"],
        ["Target", safe_text(target_column) if target_metrics else "Unavailable"]
    ]

    elements.append(create_table(mapped_fields, [180, 260]))

    # NUMERIC ANALYSIS
    elements.append(Paragraph("4. Numeric Data Analysis", heading_style))

    numeric_columns = report_data.select_dtypes(
        include="number"
    ).columns.tolist()

    numeric_columns = [
        col for col in numeric_columns
        if col not in [id_column, target_column]
    ]

    if numeric_columns:
        numeric_table = [["Column", "Average", "Minimum", "Maximum"]]

        for column in numeric_columns[:12]:
            series = pd.to_numeric(
                report_data[column],
                errors="coerce"
            ).dropna()

            if series.empty:
                continue

            numeric_table.append([
                safe_text(column),
                format_number(series.mean()),
                format_number(series.min()),
                format_number(series.max())
            ])

        if len(numeric_table) > 1:
            elements.append(
                create_table(numeric_table, [150, 100, 90, 100])
            )
        else:
            elements.append(
                Paragraph("No valid numeric values available.", normal_style)
            )
    else:
        elements.append(
            Paragraph("No numeric columns were available.", normal_style)
        )

    # CATEGORY ANALYSIS
    elements.append(Paragraph("5. Category Analysis", heading_style))

    selected_columns = []

    candidates = [
        category_column,
        *report_data.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()
    ]

    for column in candidates:
        if (
            column
            and column in report_data.columns
            and column not in [target_column, id_column]
            and column not in selected_columns
        ):
            selected_columns.append(column)

    if selected_columns:
        for column in selected_columns[:5]:
            elements.append(
                Paragraph(f"<b>{safe_text(column)}</b>", normal_style)
            )

            counts = (
                report_data[column]
                .astype("string")
                .fillna("Missing")
                .value_counts()
                .head(6)
            )

            category_table = [["Category", "Records", "Share"]]

            for category, count in counts.items():
                share = count / total_records * 100 if total_records else 0
                category_table.append([
                    safe_text(category),
                    f"{count:,}",
                    f"{share:.2f}%"
                ])

            elements.append(
                create_table(category_table, [220, 100, 100])
            )
            elements.append(Spacer(1, 8))
    else:
        elements.append(
            Paragraph("No suitable categorical columns were found.", normal_style)
        )

    # TARGET ANALYSIS
    if target_metrics:
        elements.append(Paragraph("6. Target Analysis", heading_style))

        normalized_target = data[target_column].map(normalize_label)
        valid_target = normalized_target.dropna()

        class_counts = valid_target.value_counts()
        target_table = [["Target Class", "Records", "Rate"]]

        for label, count in class_counts.items():
            rate = count / len(valid_target) * 100
            target_table.append([
                safe_text(label),
                f"{count:,}",
                f"{rate:.2f}%"
            ])

        elements.append(
            create_table(target_table, [180, 100, 100])
        )

        elements.append(Paragraph(
            "These figures describe historical target distribution. "
            "They do not establish causation or predict future outcomes.",
            small_style
        ))

    # DATA QUALITY
    elements.append(Paragraph("7. Data Quality Observations", heading_style))

    quality_notes = [
        f"Missing values: {missing_cells:,}",
        f"Exact duplicate rows: {duplicate_records:,}",
        f"Dataset completeness: {completeness:.2f}%"
    ]

    for note in quality_notes:
        elements.append(Paragraph(f"• {note}", normal_style))

    # RECOMMENDATIONS
    elements.append(Paragraph("8. Business Recommendations", heading_style))

    recommendations = [
        "Review missing values in important business columns.",
        "Investigate duplicate records before removing them.",
        "Check numeric indicators for unusual or inconsistent values.",
        "Compare category distributions to understand important segments.",
        "Validate column definitions and data collection consistency."
    ]

    if target_metrics:
        recommendations.extend([
            "Monitor the confirmed positive-target rate over time.",
            "Investigate segments with comparatively higher positive rates.",
            "Use model evaluation and additional evidence before business decisions."
        ])

    for recommendation in recommendations:
        elements.append(Paragraph(f"• {recommendation}", normal_style))
        elements.append(Spacer(1, 5))

    # FOOTER
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "Generated by ChurnWatch | Business Intelligence & Analytics",
        ParagraphStyle(
            "Footer",
            parent=normal_style,
            alignment=TA_CENTER,
            textColor=colors.grey,
            fontSize=9
        )
    ))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes
