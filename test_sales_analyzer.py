import unittest
import pandas as pd
from datetime import datetime
from sales_analyzer import (
    load_data,
    validate_data,
    get_summary,
    get_segment_analysis,
    get_trends_and_anomalies,
    get_forecast,
    get_recommendations,
    get_outreach_content,
    get_dashboard_kpis,
    analyze_sales_data,
)

class TestSalesAnalyzer(unittest.TestCase):

    def setUp(self):
        self.valid_data = [
            {'transaction_id': 'S0001', 'date': '2025-09-06', 'customer_id': 'C123', 'customer_segment': 'Repeat', 'region': 'Central', 'product_id': 'P45', 'product_name': 'Classic Tee', 'category': 'Apparel', 'quantity': 2, 'unit_price': 15.00, 'discount': '10%', 'total': 27.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
            {'transaction_id': 'S0002', 'date': '2025-09-16', 'customer_id': 'C124', 'customer_segment': 'New', 'region': 'North', 'product_id': 'P46', 'product_name': 'Sport Hoodie', 'category': 'Apparel', 'quantity': 1, 'unit_price': 45.00, 'discount': 5.00, 'total': 40.00, 'payment_method': 'PayPal', 'lead_source': 'Email', 'status': 'Completed'},
            {'transaction_id': 'S0003', 'date': '2025-09-25', 'customer_id': 'C123', 'customer_segment': 'Repeat', 'region': 'Central', 'product_id': 'P47', 'product_name': 'Slim Jeans', 'category': 'Apparel', 'quantity': 1, 'unit_price': 60.00, 'discount': '0%', 'total': 60.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
            {'transaction_id': 'S0004', 'date': '2025-10-01', 'customer_id': 'C125', 'customer_segment': 'High Value', 'region': 'South', 'product_id': 'P45', 'product_name': 'Classic Tee', 'category': 'Apparel', 'quantity': 3, 'unit_price': 15.00, 'discount': '10%', 'total': 40.50, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
            {'transaction_id': 'S0006', 'date': '2025-10-06', 'customer_id': 'C127', 'customer_segment': 'High Value', 'region': 'Central', 'product_id': 'P49', 'product_name': 'Luxury Watch', 'category': 'Accessories', 'quantity': 1, 'unit_price': 250.00, 'discount': 50, 'total': 200.00, 'payment_method': 'Card', 'lead_source': 'Web', 'status': 'Completed'},
        ]
        self.df = load_data(self.valid_data)

    def test_load_data(self):
        self.assertIsInstance(self.df, pd.DataFrame)
        self.assertEqual(len(self.df), 5)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(self.df['date']))

    def test_validate_data_valid(self):
        report = validate_data(self.df)
        self.assertEqual(len(report['errors']), 0)
        self.assertEqual(len(report['warnings']), 0)

    def test_validate_data_invalid(self):
        invalid_data = self.valid_data.copy()
        invalid_data.append({'transaction_id': 'S0005', 'date': '2025-10-04', 'customer_id': 'C126', 'customer_segment': 'New', 'region': 'East', 'product_id': 'P48', 'product_name': 'Leather Belt', 'category': 'Accessories', 'quantity': 1, 'unit_price': 25.00, 'discount': 'invalid', 'total': 25.00, 'payment_method': 'Cash', 'lead_source': 'Call', 'status': 'Pending'})
        invalid_df = load_data(invalid_data)
        report = validate_data(invalid_df)
        self.assertGreater(len(report['errors']), 0)

    def test_get_summary(self):
        summary = get_summary(self.df)
        self.assertIn('daily', summary)
        self.assertIn('weekly', summary)
        self.assertAlmostEqual(summary['daily']['total_sales'], 367.5, places=2)
        self.assertEqual(summary['daily']['transactions'], 5)

    def test_get_segment_analysis(self):
        segments = get_segment_analysis(self.df)
        self.assertIn('High Value', segments)
        self.assertIn('New', segments)
        self.assertIn('Repeat', segments)
        self.assertEqual(segments['Repeat']['average_order_frequency'], "2.00")

    def test_get_trends_and_anomalies(self):
        trends = get_trends_and_anomalies(self.df)
        self.assertIn('trends', trends)
        self.assertIn('anomalies', trends)

    def test_get_forecast(self):
        forecast = get_forecast(self.df)
        self.assertIn('4_week_forecast', forecast)
        self.assertIn('confidence', forecast)

    def test_get_recommendations(self):
        segments = get_segment_analysis(self.df)
        recommendations = get_recommendations(self.df, segments)
        self.assertIsInstance(recommendations, list)
        self.assertGreater(len(recommendations), 0)

    def test_get_outreach_content(self):
        outreach = get_outreach_content(self.df)
        self.assertIn('high_value_lapsed_customers', outreach)
        self.assertIn('new_customers_after_first_purchase', outreach)
        self.assertIn('cart_abandoners_within_48_hours', outreach)

    def test_get_dashboard_kpis(self):
        kpis = get_dashboard_kpis()
        self.assertIsInstance(kpis, list)
        self.assertEqual(len(kpis), 6)

    def test_analyze_sales_data(self):
        json_output = analyze_sales_data(self.valid_data)
        import json
        data = json.loads(json_output)
        self.assertIn('validation', data)
        self.assertIn('summary', data)
        self.assertIn('segments', data)
        self.assertIn('trends', data)
        self.assertIn('forecast', data)
        self.assertIn('recommendations', data)
        self.assertIn('outreach', data)
        self.assertIn('dashboard_kpis', data)

if __name__ == '__main__':
    unittest.main()