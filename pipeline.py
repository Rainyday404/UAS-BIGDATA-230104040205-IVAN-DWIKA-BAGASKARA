import pandas as pd
import random
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, hour, sum as _sum

print("1. Menginisialisasi Spark Session...")
spark = SparkSession.builder \
    .appName("UAS_BigData_Retail") \
    .config("spark.sql.session.timeZone", "UTC") \
    .getOrCreate()

# --- TUGAS 1: GENERATE DATA ---
print("2. Men-generate data pengunjung (180 menit)...")
zones = ['FoodCourt', 'FashionArea', 'Cinema']
start_time = datetime.now()
data = []

for i in range(180): # 180 menit
    current_time = start_time + timedelta(minutes=i)
    for zone in zones:
        data.append({
            'timestamp': current_time,
            'zone': zone,
            'visitor_count': random.randint(10, 500)
        })

# Konversi ke Spark DataFrame
pdf = pd.DataFrame(data)
sdf = spark.createDataFrame(pdf)

# --- TUGAS 2: SPARK TRANSFORMATION ---
print("3. Melakukan Spark Transformation...")

# 2.1 Total pengunjung tiap zona
total_visitor = sdf.groupBy('zone') \
    .agg(_sum('visitor_count').alias('total_visitor'))

# 2.2 Tren pengunjung tiap 15 menit
trend_15m = sdf.groupBy('zone', window('timestamp', '15 minutes')) \
    .agg(_sum('visitor_count').alias('visitor_count')) \
    .select('zone', col('window.start').alias('time'), 'visitor_count') \
    .orderBy('time')

# 2.3 Dataset AI berdasarkan hour
ml_dataset = sdf.withColumn('hour', hour('timestamp')) \
    .groupBy('zone', 'hour') \
    .agg(_sum('visitor_count').alias('visitor_count')) \
    .orderBy('hour')

# --- TUGAS 3: SIMPAN PARQUET ---
print("4. Menyimpan data ke format Parquet...")
total_visitor.write.mode("overwrite").parquet("output/visitor_total")
trend_15m.write.mode("overwrite").parquet("output/visitor_time")
ml_dataset.write.mode("overwrite").parquet("output/ml_visitor")

print("Pipeline Selesai! Data berhasil disimpan di folder output/")
spark.stop()