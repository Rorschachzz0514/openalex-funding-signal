import pathlib
import pandas as pd
import json, pathlib, tqdm

sum_count = 0
total_count = 0

# 4列：
# Number of publications(论文的数量)
# Average number of citations（平均引用量）
# Average number of funding sources（几个基金赞助它了）
# Percentage of funding support (%) （赞助覆盖的比率 有fund的除以总共的论文）


file_path = pathlib.Path('../data/filter_works.json')
subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science', 'Nanotechnology'}


# 1. 只有横纵标题，没有数据
row_labels = ['Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science', 'Nanotechnology']
col_labels = ['Num_of_publications', 'Num_of_citations','Num_of_founding_sources','Is_funded','Avg_of_citations', 'Avg_of_funding_sources','Percentage_of_funding_support']

bad_lines = 0
# 2. 初始化 n×m 全 NaN 表
df = pd.DataFrame(0,index=row_labels, columns=col_labels)
# with file_path.open(encoding='utf-8') as f:
#     total_lines = sum(1 for _ in f)
# print(total_lines)
total_lines=9556484
with open(file_path, 'r', encoding='utf-8') as f:
    progress = tqdm.tqdm(f, total=total_lines, desc='处理文件中',unit='行', unit_scale=True, mininterval=0.5)
    #for line_num, line in enumerate(f, 1):
    for line in progress:
        # if total_count==100000:
        #     break
        line = line.strip()
        if not line:  # 跳过空行
            continue

        try:
            # 逐行解析 JSON 对象
            import json

            row = json.loads(line)
            total_count += 1

            # if total_count % 10000 == 0:
            #     print(f"已处理 {total_count} 行，找到 {total_count} 条合格的记录")


            for concept in row.get('concepts', []):
                #count=0
                if concept.get('display_name') in row_labels:
                    subject=concept['display_name']
                    df.at[subject,'Num_of_publications'] += 1 #将该文章发表量统计进学科
                    # count+=1
                    # if count!=1:
                    #     print(count)
            df.at[subject,'Num_of_citations'] += row.get('cited_by_count')  #统计该文章被引用量统计进学科cited_by_count
            df.at[subject,'Num_of_founding_sources'] += len(row.get('grants')) #统计该文章支持的基金数量
            if len(row.get('grants')) > 0:
                df.at[subject,'Is_funded'] += 1
            # print('Num_of_publications:'+str(df.at[subject,'Num_of_publications']))
            # print('Nvg_of_citations:'+str(df.at[subject,'Avg_of_citations']))
            # print('Num_of_founding_sources:'+str(df.at[subject,'Num_of_founding_sources']))


        except json.JSONDecodeError as e:
            print(f"第 {total_count} 行 JSON 解析错误: {e}")
            print(f"问题行内容: {line[:100]}...")  # 显示前100个字符
            bad_lines += 1
            continue
        # 实时更新进度条后缀
        progress.set_postfix({'有效记录': f'{total_count:,}', '坏行': bad_lines})
print(f"总计: {total_count} 条记录")
# print(f"含 grants 的记录: {sum_count} 条")
for row_label in row_labels:
    df.at[row_label,'Avg_of_citations'] =df.at[row_label,'Num_of_citations']/df.at[row_label,'Num_of_publications']
    df.at[row_label,'Avg_of_funding_sources'] =df.at[row_label,'Num_of_founding_sources']/df.at[row_label,'Num_of_publications']
    df.at[row_label,'Percentage_of_funding_support'] =df.at[row_label,'Is_funded']/df.at[row_label,'Num_of_publications']
df.to_csv('../data/statistics_by_subjects.csv', index=True, encoding='utf-8-sig')   # 不要行索引就 index=False