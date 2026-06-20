import numpy as np

# Определяем структуру данных
dt = np.dtype([
    ('ts', np.int32),
    ('cam_id', np.int16),
    ('veh', np.uint16),
    ('wait', np.float32),
    ('viol_r', np.float32),
    ('cong', np.float32)
])

data = np.genfromtxt('data_variant_49.csv', delimiter=',', dtype=dt, skip_header=1, invalid_raise=False)

# 1 NaN Inf
all_rows = data.shape[0] # Сколько строк
mem_bytes = data.nbytes # Размер в байтах
mem_mb = mem_bytes / (1024 ** 2) # переводим в мбайты

print(f"Строк обработано: {all_rows}")
print(f"Объем памяти: {mem_bytes} байт ({mem_mb:.2f} МБ)")

float_stolb = ['wait', 'viol_r', 'cong'] # все столбцы с float
total_nan_inf = 0

for stolb in float_stolb:
    a = data[stolb]
    total_nan_inf += np.sum(np.isnan(a) | np.isinf(a))

    data[stolb] = np.where((np.isnan(a) | np.isinf(a)), 0.0, data[stolb])

error_share = total_nan_inf / (all_rows * len(float_stolb))
if error_share > 0.03:
    print(f"ВНИМАНИЕ: NaN/Inf > 3% ({error_share:.2%})")

# сохранили массив
np.save('traffic_data.npy', data)
data = np.load('traffic_data.npy')

# 2 Очистка и фильтрация
anomalies_mask = (data['veh'] < 0) | (data['wait'] < 0) | (data['viol_r'] < 0) | (data['viol_r'] > 1)
sum_anomalies = np.sum(anomalies_mask)
print("Кол-во аномалий: ", sum_anomalies, ". Доля от общего кол-ва: ", f"{sum_anomalies/all_rows:.2%}")

# Очистка
data['veh'] = np.where(data['veh'] < 0, 0, data['veh'])
data['wait'] = np.where(data['wait'] < 0.0, 0.0, data['wait'])
np.clip(data['viol_r'], 0.0, 1.0, out=data['viol_r'])

# 3 Группировка
unique_cams, counts = np.unique(data['cam_id'], return_counts=True)

print(f"Всего групп (камер): {len(unique_cams)}")
print("Мощность групп (первые 5 для примера):")
for cam, count in list(zip(unique_cams, counts))[:5]:
    print(f" - - Камера {cam}: {count} строк")

cong_z_score = np.zeros_like(data['cong']) # для хранения нормализованного cong

for cam, count in zip(unique_cams, counts):
    mask = data['cam_id'] == cam

    middle_wait = np.mean(data['wait'][mask])
    max_veh = np.max(data['veh'][mask])

    # нормализуем cong minmax (0.0-1.0)
    group_cong = data['cong'][mask]
    cong_min = np.min(group_cong)
    cong_max = np.max(group_cong)

    minmax = (cong_max - cong_min)
    normalized_cong = np.where(minmax > 0, (group_cong - cong_min) / minmax, 0.0)

    # z-score нормализация (0 - середина)
    mean_g = np.mean(normalized_cong)
    std_g = np.std(normalized_cong)

    cong_z_score[mask] = np.where(std_g > 0, (normalized_cong - mean_g) / std_g, 0.0)

# добавляем новые столбцы
new_dt = np.dtype(data.dtype.descr + [
    ('cong_z_score', np.float32), #нормализованный индекс загруженности
    ('moving_avg_wait', np.float32), #скользящее среднее для wait
    ('diff_cong', np.float32), #разность индекса загруженности
    ('viol_per_veh', np.float32), #нарушений на машину
    ('wait_lag', np.float32) #предыдущее wait
])

# переезжаем
extended_data = np.zeros(data.shape, dtype=new_dt)
for field in data.dtype.names:
    extended_data[field] = data[field]

extended_data['cong_z_score'] = cong_z_score
np.save('traffic_normalized.npy', extended_data)

# 4 Скользящее окно
k = 45
# [1, 2, 3 ,4 ] [1, 3, 6, 10]
cum_sum_wait = np.cumsum(extended_data['wait']) #кумулятивная сумма
moving_avg_wait = np.zeros_like(extended_data['wait']) #для хранения

[0, 0, 12, 45, 67] [12, 12, 45, 67]
moving_avg_wait[k-1:] = (cum_sum_wait[k-1:] - cum_sum_wait[:-k+1]) / k #высчитываем скользящее среднее
moving_avg_wait[:k-1] = moving_avg_wait[k-1]
extended_data['moving_avg_wait'] = moving_avg_wait

# Скорость изменения индекса загруженности через np.diff
diff_c = np.diff(extended_data['cong'])
extended_data['diff_cong'] = np.pad(diff_c, (1, 0), mode='constant', constant_values=0.0)


# 5 Feature Engineering
# Считаем новый столбец "кол-во нарушений на машину"
extended_data['viol_per_veh'] = np.where(extended_data['veh'] > 0, extended_data['viol_r'] / extended_data['veh'], 0.0)

# условная агрегация (в периоды высокой пробки)
high_cong_mask = extended_data['cong'] > 0.7
aggregation_results = []

for cam in unique_cams:
    cam_mask = (extended_data['cam_id'] == cam) & high_cong_mask
    if np.any(cam_mask):
        sub_data = extended_data['moving_avg_wait'][cam_mask]
        aggregation_results.append([cam, np.mean(sub_data), np.median(sub_data), np.percentile(sub_data, 90)])
    else:
        aggregation_results.append([cam, 0.0, 0.0, 0.0])

aggregation_results = np.array(aggregation_results)


# 6 Лаговые признаки
extended_data['wait_lag'] = np.roll(extended_data['wait'], 1)
extended_data['wait_lag'][0] = extended_data['wait'][0]

wait_diff = extended_data['wait'] - extended_data['wait_lag']
signs = np.sign(wait_diff)

unique_signs, counts_signs = np.unique(signs, return_counts=True)
print("Распределение динамики времени ожидания:")
for sign, count in zip(unique_signs, counts_signs):
    status = "Рост" if sign > 0 else ("Падение" if sign < 0 else "Стабильно")
    print(f"  - {status}: {count} раз ({count / len(signs):.2%})")
print("")

# 7 Групповая робастная замена выбросов
total_iqr_replacements = 0

print("Замены выбросов IQR по группам:")
for cam in unique_cams:
    cam_mask = extended_data['cam_id'] == cam
    group_wait = extended_data['wait'][cam_mask]

    if len(group_wait) == 0:
        continue

    q1 = np.percentile(group_wait, 25)
    q3 = np.percentile(group_wait, 75)
    iqr = q3 - q1

    low_b = q1 - 1.5 * iqr
    high_b = q3 + 1.5 * iqr

    g_median = np.median(group_wait)

    outliers = (group_wait < low_b) | (group_wait > high_b)
    group_replacements = np.sum(outliers)
    total_iqr_replacements += np.sum(outliers)

    if group_replacements > 0:
        print(f"Камера {cam}: заменено {group_replacements} аномалий")

    extended_data['wait'][cam_mask] = np.where(outliers, g_median, group_wait)

print(f"Всего заменено выбросов по методу IQR: {total_iqr_replacements}")
print(f"Доля измененных записей: {total_iqr_replacements / all_rows:.2%}\n")

# 8 Проверка логики
logic_mask = (extended_data['veh'] == 0) & (extended_data['cong'] > 0.0)
violations = np.sum(logic_mask)

print(f"Выявлено логических нарушений: {violations} ({violations / all_rows:.2%})")

extended_data['cong'] = np.where(logic_mask, 0.0, extended_data['cong'])
print("Логическая целостность данных восстановлена.\n")

# 9 частотный анализ
cams_list, cams_counts = np.unique(extended_data['cam_id'], return_counts=True)

rare_mask = (cams_counts / all_rows) < 0.01
rare_ids = cams_list[rare_mask]

print(f"Количество редких камер для объединения: {len(rare_ids)}")

is_rare = np.isin(extended_data['cam_id'], rare_ids)
extended_data['cam_id'] = np.where(is_rare, 0, extended_data['cam_id'])

print("Редкие категории успешно упакованы в ID 0 (OTHER).")