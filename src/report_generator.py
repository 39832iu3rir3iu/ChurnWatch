
from io import BytesIO
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def generate_business_report(df):
    """
    Generate a PDF business report from customer churn data.
    Returns PDF content as bytes.
    """

    if df is None or df.empty:
        raise ValueError("No customer data available for report generation.")

    df = df.copy()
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

    normal_style = styles["BodyText"]

    elements = []

    # Title
    elements.append(Paragraph("ChurnWatch", title_style))
    elements.append(
        Paragraph("Customer Churn Intelligence - Business Report",
                  styles["Heading3"])
    )
    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            f"Report Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            normal_style
        )
    )
    elements.append(Spacer(1, 18))

    # Basic calculations
    total_customers = len(df)
    churned_customers = (
        df["Churn"].astype(str).str.strip().str.lower() == "yes"
    ).sum()

    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers else 0
    )

    retained_customers = total_customers - churned_customers

    avg_monthly_charges = (
        pd.to_numeric(df["MonthlyCharges"], errors="coerce").mean()
        if "MonthlyCharges" in df.columns else 0
    )

    churned_df = df[
        df["Churn"].astype(str).str.strip().str.lower() == "yes"
    ]

    churned_monthly_charges = (
        pd.to_numeric(
            churned_df["MonthlyCharges"], errors="coerce"
        ).sum()
        if "MonthlyCharges" in df.columns else 0
    )

    # Executive Summary
    elements.append(Paragraph("1. Executive Summary", heading_style))

    summary = (
        f"This report analyzes <b>{total_customers:,}</b> customer records. "
        f"Out of these, <b>{churned_customers:,}</b> customers have churned, "
        f"resulting in a churn rate of <b>{churn_rate:.2f}%</b>. "
        f"The remaining <b>{retained_customers:,}</b> customers are retained."
    )

    elements.append(Paragraph(summary, normal_style))
    elements.append(Spacer(1, 12))

    # Customer Overview
    elements.append(Paragraph("2. Customer Overview", heading_style))

    overview_data = [
        ["Metric", "Value"],
        ["Total Customers", f"{total_customers:,}"],
        ["Churned Customers", f"{churned_customers:,}"],
        ["Retained Customers", f"{retained_customers:,}"],
        ["Churn Rate", f"{churn_rate:.2f}%"],
        ["Average Monthly Charges", f"${avg_monthly_charges:,.2f}"]
    ]

    overview_table = Table(overview_data, colWidths=[260, 180])
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EAF0F6")])
    ]))

    elements.append(overview_table)

    # Churn Analysis
    elements.append(Paragraph("3. Churn Analysis", heading_style))

    churn_text = (
        f"The dataset contains {churned_customers:,} churned customers. "
        f"Their combined recorded monthly charges are "
        f"${churned_monthly_charges:,.2f}. "
        "This figure represents historical monthly charges associated "
        "with churned customers; it is not a forecast of future revenue loss."
    )

    elements.append(Paragraph(churn_text, normal_style))

    # Contract Analysis
    if "Contract" in df.columns:
        elements.append(
            Paragraph("4. Churn by Contract Type", heading_style)
        )

        contract_data = [["Contract Type", "Customers", "Churned", "Churn Rate"]]

        for contract in df["Contract"].dropna().unique():
            group = df[df["Contract"] == contract]
            group_churned = (
                group["Churn"].astype(str).str.strip().str.lower() == "yes"
            ).sum()

            group_rate = (
                group_churned / len(group) * 100 if len(group) else 0
            )

            contract_data.append([
                str(contract),
                str(len(group)),
                str(group_churned),
                f"{group_rate:.2f}%"
            ])

        contract_table = Table(
            contract_data,
            colWidths=[150, 90, 90, 110]
        )

        contract_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#EAF0F6")])
        ]))

        elements.append(contract_table)

    # Business Recommendations
    elements.append(
        Paragraph("5. Business Recommendations", heading_style)
    )

    recommendations = [
        "Monitor customer groups with comparatively higher churn rates.",
        "Review contract types and payment methods associated with churn.",
        "Study customer feedback and service-related issues.",
        "Develop targeted retention strategies for at-risk customer groups.",
        "Track churn rate regularly to evaluate retention performance."
    ]

    for recommendation in recommendations:
        elements.append(
            Paragraph(f"• {recommendation}", normal_style)
        )
        elements.append(Spacer(1, 5))

    # Footer note
    elements.append(Spacer(1, 20))
    elements.append(
        Paragraph(
            "Generated by ChurnWatch | Customer Churn Intelligence",
            ParagraphStyle(
                "Footer",
                parent=normal_style,
                alignment=TA_CENTER,
                textColor=colors.grey,
                fontSize=9
            )
        )
    )

    doc.build(elements)

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes
