-- Create the sales table
CREATE TABLE IF NOT EXISTS daily_sales (
    sale_date DATE PRIMARY KEY,
    units_sold INT,
    revenue REAL,
    is_holiday INT -- 1 if holiday, 0 otherwise (useful feature engineering!)
);