import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

def load_data(data):
    """Loads sales data from a list of dictionaries into a pandas DataFrame."""
    df = pd.DataFrame(data)
    # Convert date column to datetime objects
    df['date'] = pd.to_datetime(df['date'])
    return df

def validate_data(df):
    """Validates the sales data for missing or inconsistent fields."""
    errors = []
    warnings = []

    # Check for missing values
    for col in ['transaction_id', 'date', 'customer_id', 'product_id', 'quantity', 'unit_price', 'total']:
        if df[col].isnull().any():
            errors.append(f"Missing values in column: {col}")

    # Check data types
    if not pd.api.types.is_datetime64_any_dtype(df['date']):
        errors.append("Date column is not in datetime format.")
    if not pd.api.types.is_numeric_dtype(df['quantity']):
        warnings.append("Quantity column should be numeric.")
    if not pd.api.types.is_numeric_dtype(df['unit_price']):
        warnings.append("Unit price column should be numeric.")
    if not pd.api.types.is_numeric_dtype(df['total']):
        warnings.append("Total column should be numeric.")

    # Validate discount format and calculate total
    for index, row in df.iterrows():
        try:
            quantity = row['quantity']
            unit_price = row['unit_price']
            discount_val = row['discount']
            total = row['total']

            if isinstance(discount_val, str) and discount_val.endswith('%'):
                discount = float(discount_val.strip('%')) / 100
                calculated_total = quantity * unit_price * (1 - discount)
            else:
                discount = float(discount_val)
                calculated_total = quantity * unit_price - discount

            if not np.isclose(total, calculated_total, rtol=1e-2):
                warnings.append(f"Inconsistent total for transaction {row['transaction_id']}. "
                                f"Expected: {calculated_total:.2f}, Got: {total:.2f}")
        except (ValueError, TypeError):
            errors.append(f"Invalid discount format for transaction {row['transaction_id']}: {row['discount']}")

    return {"errors": errors, "warnings": warnings}


def analyze_sales_data(data):
    """
    Analyzes sales data and generates a comprehensive report.
    """
    df = load_data(data)
    validation_report = validate_data(df)

    # If there are errors, return only the validation report
    if validation_report["errors"]:
        return json.dumps({"validation": validation_report}, indent=2)

    summary = get_summary(df)
    segments = get_segment_analysis(df)
    trends = get_trends_and_anomalies(df)
    forecast = get_forecast(df)
    recommendations = get_recommendations(df, segments)
    outreach = get_outreach_content(df)
    dashboard_kpis = get_dashboard_kpis()

    return json.dumps({
        "validation": validation_report,
        "summary": summary,
        "segments": segments,
        "trends": trends,
        "forecast": forecast,
        "recommendations": recommendations,
        "outreach": outreach,
        "dashboard_kpis": dashboard_kpis
    }, indent=2, default=str)

def get_dashboard_kpis():
    """Returns a list of essential KPIs for a sales dashboard."""
    kpis = [
        {"kpi": "Total Sales", "explanation": "Measures the total revenue generated over a period, indicating overall business performance."},
        {"kpi": "Average Order Value (AOV)", "explanation": "Shows the average amount spent per transaction, helping to understand customer purchasing behavior."},
        {"kpi": "Conversion Rate", "explanation": "Indicates the percentage of leads that result in a sale, measuring marketing and sales effectiveness."},
        {"kpi": "Customer Lifetime Value (CLV)", "explanation": "Projects the total revenue a business can expect from a single customer account, guiding retention strategies."},
        {"kpi": "Churn Rate", "explanation": "The rate at which customers stop doing business with a company, highlighting customer satisfaction and loyalty."},
        {"kpi": "Top Selling Products", "explanation": "Identifies the most popular products, informing inventory, marketing, and sales focus."}
    ]
    return kpis

def get_outreach_content(df):
    """Generates personalized outreach content for different customer targets."""

    # Content for High Value lapsed customers
    high_value_lapsed = {
        "email_subject": "We Miss You, {{first_name}}! Here's a Special Offer.",
        "email_body_short": "Hi {{first_name}},\n\nWe haven't seen you since {{last_purchase_date}}. Come back and enjoy a {{discount_code}} discount on your next purchase of {{product_name}} or any other item.",
        "email_body_long": "Hi {{first_name}},\n\nIt's been a while since your last purchase on {{last_purchase_date}}. We value you as a customer and would love to see you again. As a token of our appreciation, we're offering you a {{discount_code}} discount on your next order. We've got new items in stock we think you'll love, especially our {{product_name}}.",
        "sms": "Hi {{first_name}}, we miss you! Get {{discount_code}} off your next purchase. Come back and see what's new!"
    }

    # Content for New customers
    new_customers = {
        "email_subject": "Welcome, {{first_name}}! Thanks for your first purchase.",
        "email_body_short": "Hi {{first_name}},\n\nThank you for your recent purchase of {{product_name}}. We're so glad to have you as a customer. Here's a {{discount_code}} discount for your next order.",
        "email_body_long": "Hi {{first_name}},\n\nWelcome to our family! We appreciate you choosing us for your recent purchase of {{product_name}}. We hope you love it! To help you get started, we're giving you a {{discount_code}} discount on your next purchase. We look forward to serving you again.",
        "sms": "Welcome, {{first_name}}! Thanks for your first order. Use code {{discount_code}} for a discount on your next purchase."
    }

    # Content for Cart Abandoners (placeholder, as data is not available)
    cart_abandoners = {
        "email_subject": "Did You Forget Something, {{first_name}}?",
        "email_body_short": "Hi {{first_name}},\n\nLooks like you left {{product_name}} in your cart. It's still waiting for you! Use code {{discount_code}} to complete your purchase with a discount.",
        "email_body_long": "Hi {{first_name}},\n\nWe noticed you left {{product_name}} in your shopping cart. Don't miss out! It's a popular item and we can't guarantee it will be in stock for long. To make it easier, we're offering you a {{discount_code}} discount. Complete your order today!",
        "sms": "Still thinking about the {{product_name}} in your cart? It's yours! Use code {{discount_code}} for a discount."
    }

    return {
        "high_value_lapsed_customers": high_value_lapsed,
        "new_customers_after_first_purchase": new_customers,
        "cart_abandoners_within_48_hours": cart_abandoners
    }

def get_recommendations(df, segments):
    """Generates actionable recommendations based on sales data analysis."""
    recommendations = []

    # Recommendation for high-value customers
    if 'High Value' in segments and float(segments['High Value']['revenue_share'].strip('%')) > 50:
        recommendations.append({
            "recommendation": "Launch a loyalty program for high-value customers to increase retention.",
            "expected_impact": "High",
            "urgency": "High",
            "rationale": "High-value customers drive a significant portion of revenue, so retaining them is critical."
        })

    # Recommendation for new customers
    if 'New' in segments and float(segments['New']['churn_signals'].split('%')[0]) > 50:
        recommendations.append({
            "recommendation": "Implement a welcome email series to engage new customers and reduce churn.",
            "expected_impact": "Medium",
            "urgency": "High",
            "rationale": "A high churn rate among new customers indicates a need for better onboarding."
        })

    # Recommendation for top products
    top_products = df['product_name'].value_counts().nlargest(3).index.tolist()
    if len(top_products) > 0:
        recommendations.append({
            "recommendation": f"Ensure sufficient inventory for top-selling products: {', '.join(top_products)}.",
            "expected_impact": "High",
            "urgency": "Medium",
            "rationale": "Stockouts of popular items can lead to significant lost sales."
        })

    # Cross-selling recommendation
    if 'Repeat' in segments:
        recommendations.append({
            "recommendation": "Create cross-sell promotions for repeat customers to increase average order value.",
            "expected_impact": "Medium",
            "urgency": "Medium",
            "rationale": "Repeat customers are more likely to respond to offers for complementary products."
        })

    return recommendations

def get_forecast(df):
    """Generates a 4-week revenue forecast."""
    # Ensure all required columns are present
    required_columns = ['date', 'total', 'status']
    if not all(col in df.columns for col in required_columns):
        return {"error": "Missing one or more required columns for forecasting."}

    # Filter for completed transactions
    completed_df = df[df['status'] == 'Completed'].copy()

    # Resample data by week to get weekly total sales
    weekly_sales = completed_df.set_index('date')['total'].resample('W-Mon').sum()

    if len(weekly_sales) < 4:
        return {
            "4_week_forecast": 0,
            "confidence": "Low",
            "drivers": "Insufficient historical data (less than 4 weeks)."
        }

    # Simple forecasting model: linear trend projection
    y = weekly_sales.values
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)

    # Forecast the next 4 weeks
    future_x = np.arange(len(y), len(y) + 4)
    forecasted_sales = slope * future_x + intercept
    total_forecast = forecasted_sales.sum()

    # Determine confidence level
    volatility = weekly_sales.std() / weekly_sales.mean()
    if volatility > 0.5 or len(weekly_sales) < 8:
        confidence = "Low"
    elif volatility > 0.2:
        confidence = "Medium"
    else:
        confidence = "High"

    return {
        "4_week_forecast": f"${total_forecast:,.2f}",
        "confidence": confidence,
        "drivers": "Based on historical sales trends and recent performance."
    }

def get_trends_and_anomalies(df):
    """Identifies sales trends and anomalies over the last 4 weeks."""
    # Ensure all required columns are present
    required_columns = ['date', 'total', 'status']
    if not all(col in df.columns for col in required_columns):
        return {"error": "Missing one or more required columns for trend analysis."}

    # Filter for completed transactions in the last 4 weeks
    end_date = df['date'].max()
    start_date = end_date - timedelta(weeks=4)
    recent_df = df[(df['date'] >= start_date) & (df['date'] <= end_date) & (df['status'] == 'Completed')].copy()

    if recent_df.empty:
        return {"trends": "No data available for the last 4 weeks.", "anomalies": []}

    # Resample data by week
    weekly_sales = recent_df.set_index('date')['total'].resample('W-Mon').sum()

    if len(weekly_sales) < 2:
        return {"trends": "Insufficient data for trend analysis (less than 2 weeks).", "anomalies": []}

    # Trend detection (simple linear trend)
    # Using the slope of the line of best fit for weekly sales
    y = weekly_sales.values
    x = np.arange(len(y))
    slope, _ = np.polyfit(x, y, 1)

    if slope > 100:  # Arbitrary threshold for significant upward trend
        trend_desc = f"Upward trend detected with an average weekly increase of ${slope:.2f}."
    elif slope < -100:  # Arbitrary threshold for significant downward trend
        trend_desc = f"Downward trend detected with an average weekly decrease of ${abs(slope):.2f}."
    else:
        trend_desc = "Stable trend detected."

    # Anomaly detection (values exceeding 2 standard deviations from the mean)
    mean_sales = weekly_sales.mean()
    std_sales = weekly_sales.std()
    anomalies = []

    for week_start, total in weekly_sales.items():
        if abs(total - mean_sales) > 2 * std_sales:
            anomaly = {
                "date": week_start.strftime('%Y-%m-%d'),
                "value": f"${total:.2f}",
                "deviation": f"${total - mean_sales:.2f} from mean",
                "likely_cause": "Possible promotion, holiday, or data entry error."
            }
            anomalies.append(anomaly)

    return {
        "trends": trend_desc,
        "anomalies": anomalies
    }

def get_segment_analysis(df):
    """Performs segmentation analysis on customer data."""
    # Ensure all required columns are present
    required_columns = ['customer_segment', 'total', 'transaction_id', 'customer_id', 'date']
    if not all(col in df.columns for col in required_columns):
        return {"error": "Missing one or more required columns for segmentation analysis."}

    # Filter for completed transactions
    completed_df = df[df['status'] == 'Completed'].copy()
    if completed_df.empty:
        return {}

    total_revenue = completed_df['total'].sum()
    segment_analysis = {}

    for segment, group in completed_df.groupby('customer_segment'):
        revenue = group['total'].sum()
        revenue_share = (revenue / total_revenue) * 100 if total_revenue > 0 else 0

        # Calculate average order frequency
        customer_order_counts = group.groupby('customer_id')['transaction_id'].nunique()
        avg_order_frequency = customer_order_counts.mean()

        # Churn signals (simple example: no purchase in last 30 days)
        last_purchase_dates = group.groupby('customer_id')['date'].max()
        churn_signals = (datetime.now() - last_purchase_dates).dt.days > 30
        churn_rate = (churn_signals.sum() / len(last_purchase_dates)) * 100 if len(last_purchase_dates) > 0 else 0

        # Suggested next action
        if segment == 'High Value':
            next_action = "Engage with exclusive offers and loyalty programs."
        elif segment == 'Repeat':
            next_action = "Encourage repeat purchases with cross-sell and up-sell campaigns."
        elif segment == 'New':
            next_action = "Nurture with welcome series and first-purchase discounts."
        else:
            next_action = "Monitor and gather more data."

        segment_analysis[segment] = {
            "revenue_share": f"{revenue_share:.2f}%",
            "average_order_frequency": f"{avg_order_frequency:.2f}",
            "churn_signals": f"{churn_rate:.2f}% of customers are showing churn signals.",
            "suggested_next_action": next_action
        }

    return segment_analysis

def get_summary(df):
    """Computes daily and weekly summaries of sales data."""
    # Ensure all required columns are present
    required_columns = ['total', 'transaction_id', 'product_name', 'region', 'lead_source', 'status']
    if not all(col in df.columns for col in required_columns):
        return {
            "error": "Missing one or more required columns for summary generation.",
            "daily": {},
            "weekly": {}
        }

    # Filter for completed transactions only
    completed_df = df[df['status'] == 'Completed'].copy()

    if completed_df.empty:
        return {
            "daily": {},
            "weekly": {}
        }

    # Daily Summary
    daily_summary = {
        "total_sales": completed_df['total'].sum(),
        "transactions": completed_df['transaction_id'].nunique(),
        "avg_order_value": completed_df['total'].mean(),
        "top_products": completed_df['product_name'].value_counts().nlargest(3).index.tolist(),
        "top_regions": completed_df['region'].value_counts().nlargest(3).index.tolist(),
    }

    # Weekly Summary (assuming the data spans at least a week)
    weekly_summary = {
        "total_sales": completed_df['total'].sum(),
        "transactions": completed_df['transaction_id'].nunique(),
        "avg_order_value": completed_df['total'].mean(),
        "top_products": completed_df['product_name'].value_counts().nlargest(3).index.tolist(),
        "top_regions": completed_df['region'].value_counts().nlargest(3).index.tolist(),
    }

    # Conversion rate by lead source
    conversion_by_source = {}
    if 'lead_source' in completed_df.columns:
        source_counts = df['lead_source'].value_counts()
        completed_counts = completed_df['lead_source'].value_counts()

        for source, total_leads in source_counts.items():
            completed = completed_counts.get(source, 0)
            conversion_rate = (completed / total_leads) * 100 if total_leads > 0 else 0
            conversion_by_source[source] = f"{conversion_rate:.2f}%"

    daily_summary["conversion_by_lead_source"] = conversion_by_source
    weekly_summary["conversion_by_lead_source"] = conversion_by_source

    return {
        "daily": daily_summary,
        "weekly": weekly_summary
    }

if __name__ == "__main__":
    valid_example_data = [
        {'transaction_id': 'S0001', 'date': '2025-09-06', 'customer_id': 'C123', 'customer_segment': 'Repeat', 'region': 'Central', 'product_id': 'P45', 'product_name': 'Classic Tee', 'category': 'Apparel', 'quantity': 2, 'unit_price': 15.00, 'discount': '10%', 'total': 27.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
        {'transaction_id': 'S0002', 'date': '2025-09-06', 'customer_id': 'C124', 'customer_segment': 'New', 'region': 'North', 'product_id': 'P46', 'product_name': 'Sport Hoodie', 'category': 'Apparel', 'quantity': 1, 'unit_price': 45.00, 'discount': 5.00, 'total': 40.00, 'payment_method': 'PayPal', 'lead_source': 'Email', 'status': 'Completed'},
        {'transaction_id': 'S0003', 'date': '2025-09-15', 'customer_id': 'C123', 'customer_segment': 'Repeat', 'region': 'Central', 'product_id': 'P47', 'product_name': 'Slim Jeans', 'category': 'Apparel', 'quantity': 1, 'unit_price': 60.00, 'discount': '0%', 'total': 60.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
        {'transaction_id': 'S0004', 'date': '2025-09-25', 'customer_id': 'C125', 'customer_segment': 'High Value', 'region': 'South', 'product_id': 'P45', 'product_name': 'Classic Tee', 'category': 'Apparel', 'quantity': 3, 'unit_price': 15.00, 'discount': '10%', 'total': 40.50, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
        {'transaction_id': 'S0006', 'date': '2025-10-06', 'customer_id': 'C127', 'customer_segment': 'High Value', 'region': 'Central', 'product_id': 'P49', 'product_name': 'Luxury Watch', 'category': 'Accessories', 'quantity': 1, 'unit_price': 250.00, 'discount': 50, 'total': 200.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
    ]

    print("--- Full Analysis with Valid Data ---")
    analysis_result = analyze_sales_data(valid_example_data)
    print(analysis_result)

    # Example with a data validation error
    invalid_example_data = valid_example_data.copy()
    invalid_example_data.append(
        {'transaction_id': 'S0005', 'date': '2025-10-04', 'customer_id': 'C126', 'customer_segment': 'New', 'region': 'East', 'product_id': 'P48', 'product_name': 'Leather Belt', 'category': 'Accessories', 'quantity': 1, 'unit_price': 25.00, 'discount': 'invalid', 'total': 25.00, 'payment_method': 'Cash', 'lead_source': 'Call', 'status': 'Pending'}
    )
    invalid_example_data[0]['quantity'] = None

    print("\n--- Analysis with Validation Error ---")
    analysis_result_with_error = analyze_sales_data(invalid_example_data)
    print(analysis_result_with_error)