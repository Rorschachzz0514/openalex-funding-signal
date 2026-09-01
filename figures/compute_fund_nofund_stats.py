
import json, pathlib, tqdm
import pickle
import copy


journal_list={
    2017:{
        'fund':{},
        'nofund':{}
          },
    2018:{
        'fund': {},
        'nofund': {}
          },
    2019:{
        'fund': {},
        'nofund': {}
          },
    2020:{
        'fund': {},
        'nofund': {}
          },
    2021:{
        'fund': {},
        'nofund': {}
          },
    2022:{
        'fund': {},
        'nofund': {}
          },
    2023:{
        'fund': {},
        'nofund': {}
          },
    2024:{
        'fund': {},
        'nofund': {}
          },
}
total_num_average={
    'total':[],
    'num':0,
    'average':0
}

subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science'}

for year in journal_list.keys():
    for subject in subjects:
        #journal_list[year]['fund'][subject] = total_num_average
        #journal_list[year]['nofund'][subject] = total_num_average
        journal_list[year]['fund'][subject] = copy.deepcopy(total_num_average)
        journal_list[year]['nofund'][subject] = copy.deepcopy(total_num_average)
print(journal_list)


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
            if obj.get('grants') ==[]:
                str='nofund'
            else:
                str='fund'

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

            journal_list[publication_year][str][subject]['total'].append(citation_num)
            journal_list[publication_year][str][subject]['num']+=1



        except json.JSONDecodeError:
            bad_lines += 1
for i in journal_list.keys():
    for subject in subjects:
        journal_list[i]['fund'][subject]['average']=sum(journal_list[i]['fund'][subject]['total'])/journal_list[i]['fund'][subject]['num']
        journal_list[i]['nofund'][subject]['average']=sum(journal_list[i]['nofund'][subject]['total'])/journal_list[i]['nofund'][subject]['num']

print(journal_list)
with open('../data/6_draw_subjects.pkl', 'wb') as f:
    pickle.dump(journal_list, f)
