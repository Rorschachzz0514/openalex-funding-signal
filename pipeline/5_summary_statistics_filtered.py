
import json, pathlib, tqdm
import pickle
import copy
import pandas as pd


# Number of publications(论文的数量)
# Average number of citations（平均引用量）
# Average number of funding sources（几个基金赞助它了）
# Percentage of funding support (%) （赞助覆盖的比率 有fund的除以总共的论文）

subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science'}

table={
    'Mathematics':{
        'Num_of_pub':0,
        'Num_of_citation':0,
        'Num_of_funding':0,
        'is_funding':0,
        'Avg_of_citation':0,
        'Avg_of_funding':0,
        'Percent_of_funding':0
    },
    'Physics':{
        'Num_of_pub':0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation':0,
        'Avg_of_funding':0,
        'Percent_of_funding':0
    },
    'Computer science':{
        'Num_of_pub': 0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation': 0,
        'Avg_of_funding': 0,
        'Percent_of_funding': 0
    },
    'Engineering':{
        'Num_of_pub': 0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation': 0,
        'Avg_of_funding': 0,
        'Percent_of_funding': 0
    },
    'Medicine':{
        'Num_of_pub': 0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation': 0,
        'Avg_of_funding': 0,
        'Percent_of_funding': 0
    },
    'Chemistry':{
        'Num_of_pub': 0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation': 0,
        'Avg_of_funding': 0,
        'Percent_of_funding': 0
    },
    'Environmental science':{
        'Num_of_pub': 0,
        'Num_of_citation': 0,
        'Num_of_funding': 0,
        'is_funding': 0,
        'Avg_of_citation': 0,
        'Avg_of_funding_num': 0,
        'Percent_of_funding': 0
    }
}


# 读取数据
json_path='../data/filter_works_top_20.json'
file = pathlib.Path(json_path)
total_lines = 1397176
bad_lines = 0
# with json.open(encoding='utf-8') as f:
#     total_lines = sum(1 for _ in f)
print(f"文件总行数: {total_lines}")
with open(file, 'r', encoding='utf-8') as f:
    progress = tqdm.tqdm(f, total=total_lines, desc='处理文件中',unit='行', unit_scale=True, mininterval=0.5)
    for line in progress:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line) #读取每一条数据

            #首先对是否为基金进行区分
            grants=obj.get('grants')
            funding_num=len(grants)
            if obj.get('grants') ==[]:
                is_funding=False
            else:
                is_funding=True

            #读取学科
            for concept in obj.get('concepts', []):
                if concept.get('display_name') in subjects:
                    subject=concept['display_name']
                    break  # 命中一次即可，避免重复写入同一条
            try:
                #发表期刊
                journal = obj.get('primary_location').get('source').get('display_name') #读取每条数据的期刊名字
            except:
                journal = None
            #引用数量
            citation_num = obj.get('cited_by_count')
            #发表年份
            publication_year=obj.get('publication_year')

            table[subject]['Num_of_pub']+=1
            table[subject]['Num_of_citation']+=citation_num
            table[subject]['Num_of_funding']+=funding_num
            if is_funding:
                table[subject]['is_funding']+=1
                # print('hello')
            # journal_list[publication_year][str][subject]['total'].append(citation_num)
            # journal_list[publication_year][str][subject]['num']+=1



        except json.JSONDecodeError:
            bad_lines += 1

for subject in table.keys():
    table[subject]['Avg_of_citation']=table[subject]['Num_of_citation']/table[subject]['Num_of_pub']
    table[subject]['Avg_of_funding']=table[subject]['Num_of_funding']/table[subject]['Num_of_pub']
    table[subject]['Percent_of_funding']=table[subject]['is_funding']/table[subject]['Num_of_pub']
# for i in journal_list.keys():
#     for subject in subjects:
#         journal_list[i]['fund'][subject]['average']=sum(journal_list[i]['fund'][subject]['total'])/journal_list[i]['fund'][subject]['num']
#         journal_list[i]['nofund'][subject]['average']=sum(journal_list[i]['nofund'][subject]['total'])/journal_list[i]['nofund'][subject]['num']
#
# print(journal_list)
# with open('../data/6_draw_subjects.pkl', 'wb') as f:
#     pickle.dump(journal_list, f)
df = pd.DataFrame.from_dict(table, orient='index')
df.reset_index(inplace=True)
df.rename(columns={'index': 'Subject'}, inplace=True)

# 重新排列列顺序
column_order = ['Subject', 'Num_of_pub', 'Num_of_citation', 'Num_of_funding',
                'is_funding', 'Avg_of_citation', 'Avg_of_funding', 'Percent_of_funding']
df = df[column_order]

# 保存为Excel
df.to_excel('../data/7_subjects_statistics.xlsx', index=False)
print("数据已保存到 subjects_statistics.xlsx")

# 显示预览
print("\n数据预览：")
print(df.head())
