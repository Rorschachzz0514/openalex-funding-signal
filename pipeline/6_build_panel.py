
import json, pathlib, tqdm
import pickle
import copy
import pandas as pd
def change_absense_to_zero(start_year,end_year,data):

    # 将数据转换为字典，方便查找
    year_dict = {item['year']: item['cited_by_count'] for item in data}

    # 生成完整的年份范围，并填充缺失值为0
    complete_data = [
        {'year': year, 'cited_by_count': year_dict.get(year, 0)}
        for year in range(start_year, end_year + 1)
    ]

    # 按年份排序（可选，如果你需要）
    complete_data = sorted(complete_data, key=lambda x: x['year'])
    # print("原始数据:", data)
    # print("填充后的完整数据:", complete_data)
    return complete_data


# Number of publications(论文的数量)
# Average number of citations（平均引用量）
# Average number of funding sources（几个基金赞助它了）
# Percentage of funding support (%) （赞助覆盖的比率 有fund的除以总共的论文）

subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science'}

# paper_id	year	citations	funded	pub_year	paper_age	paper_age_sq	num_authors	num_institutions	num_references	num_pages	discipline
# 1	2020	0	1	2020	0	0	3	2	22	6	Computer Science
# 1	2021	1	1	2020	1	1	3	2	22	6	Computer Science
# 1	2022	2	1	2020	2	4	3	2	22	6	Computer Science
# 1	2023	3	1	2020	3	9	3	2	22	6	Computer Science
# 1	2024	4	1	2020	4	16	3	2	22	6	Computer Science
tabit_list=[]
paper_list=[]
# list_per_year={
#     'paper_id': None,
#     'year': None,
#     'citations': None,
#     'funded':None,
#     'num_fund':None,
#     'pub_year':None,
#     'paper_age':None,
#     'paper_age_sq':None,#就是上一个数的平方
#     'num_authors':None,
#     'num_institutions':None,
#     'num_references':None,
#     'num_pages':None,
#     'discipline':None
# }

# 读取数据
json_path='../data/filter_works_top_20.json'
file = pathlib.Path(json_path)
total_lines = 1397176
bad_lines = 0
paper_id=0
data_total=[]
data_total_2=[]
count=0
# with json.open(encoding='utf-8') as f:
#     total_lines = sum(1 for _ in f)
print(f"文件总行数: {total_lines}")
with open(file, 'r', encoding='utf-8') as f:
    progress = tqdm.tqdm(f, total=total_lines, desc='处理文件中',unit='行', unit_scale=True, mininterval=0.5)

    for line in progress:
        count += 1
        # if count == 300:
        #     break
        data_per_paper=[]
        line = line.strip()
        institutions=[]
        if not line:
            continue
        try:
            obj = json.loads(line) #读取每一条数据
            pub_year=obj.get('publication_year')
            total_citation_num=obj.get('cited_by_count')
            if pub_year>2021:
                continue
            # data_true_num= 2024-pub_year+1
            # if data_num != data_true_num:
            #     continue
            # year=obj.get('publication_year') #论文观测年份
            citation_with_zero=change_absense_to_zero(pub_year,2024, obj.get('counts_by_year'))
            data_num=len(citation_with_zero) # 论文每年被引用的记录条数

            pub_year=obj.get('publication_year')

            year=[i+pub_year for i in range(data_num)]
            citations=citation_with_zero
            # print('start_year:',pub_year)
            # print('end_year:',2024)
            # print('citations', citations)
            sum=0
            total_citaion_num=obj.get('cited_by_count')#论文总引用量
            for citation in citations:#论文引用列表
                sum+=citation['cited_by_count']
                #print(citation['cited_by_count'])

            if sum != total_citation_num:#判断每年的和和总引用量是否相等，若不相等，则跳过
                continue
            # for citation in citations:#论文引用列表
            #     print('cited_by_count:', citation['cited_by_count'])
            #     print(citation['cited_by_count'])
            # print('sum:',sum)
            if obj.get('grants') ==[]: #是否被资助
                funded=0
            else:
                funded=1
            num_fund=len(obj.get('grants')) #自助基金的数量
            #发表年份
            #发表年龄
            paper_age=[i for i in range(0,data_num)]
            #发表年龄的平方
            paper_age_sq=[i*i for i in paper_age]
            #作者数目
            num_authors=obj.get('authors_count')
            #组织数目
            authorships=obj.get('authorships')
            if authorships == []:
                continue
            # num_institutions=len(authorships)
            for author in authorships:
                #institutions.append()
                #print(author['institutions']['display_name'])
                if author['institutions'] == []:
                    continue
                for institution in author['institutions']:
                    institutions.append(institution['display_name'])
            institutions=set(institutions)
            num_institutions=len(institutions)
            #统计引文数量
            num_references=obj.get('referenced_works_count')
            #统计论文页数
            #print(obj.get('biblio'))
            if obj.get('biblio')['last_page'] ==None or obj.get('biblio')['first_page']==None:
                continue
            try:
                num_pages=int(obj.get('biblio')['last_page'])-int(obj.get('biblio')['first_page'])+1
            except:
                continue
            # 读取学科
            for concept in obj.get('concepts', []):
                if concept.get('display_name') in subjects:
                    discipline = concept['display_name']
                    break  # 命中一次即可，避免重复写入同一条
            # if  discipline!='Mathematics':
            #     continue
            # list_per_year = {
            #     'paper_id': None,
            #     'year': None,
            #     'citations': None,
            #     'funded': None,
            #     'num_fund': None,
            #     'pub_year': None,
            #     'paper_age': None,
            #     'paper_age_sq': None,  # 就是上一个数的平方
            #     'num_authors': None,
            #     'num_institutions': None,
            #     'num_references': None,
            #     'num_pages': None,
            #     'discipline': None
            # }
            # print('----------------------------')
            paper_id+=1 # 论文id
            # print(data_num)
            # #print(record)
            # print('----------------------------')
            # print(citations[-1]['year'])
            # print(pub_year)
            # print(year)
            # print('----------------------------')

            for i in range(0,data_num):
                record={
                    'paper_id':paper_id,
                    'year':year[i],
                    'citations':citations[-1-i]['cited_by_count'],
                    'funded':funded,
                    'num_fund':num_fund,
                    'pub_year':pub_year,
                    'paper_age':paper_age[i],
                    'paper_age_sq':paper_age_sq[i],
                    'num_authors':num_authors,
                    'num_institutions':num_institutions,
                    'num_references':num_references,
                    'num_pages':num_pages,
                    'discipline':discipline

                }
                # #tempfile=copy.deepcopy(list_per_year)
                # list_per_year['paper_id']=paper_id
                # list_per_year['year']=year
                # list_per_year['citations']=citations[i-1]
                # list_per_year['funded']=funded
                # list_per_year['num_fund']=num_fund
                # list_per_year['pub_year']=pub_year
                # list_per_year['paper_age']=paper_age[i-1]
                # list_per_year['paper_age_sq']=paper_age_sq[i-1]
                # list_per_year['num_authors']=num_authors
                # list_per_year['num_institutions']=num_institutions
                # list_per_year['num_references']=num_references
                # list_per_year['num_pages']=num_pages
                # list_per_year['discipline']=discipline
                data_per_paper.append(record)
                data_total_2.append(record)
        except json.JSONDecodeError:
            bad_lines += 1

            data_total.append(data_per_paper)



#print(data_total_2)

            #首先对是否为基金进行区分
            # grants=obj.get('grants')
            # print(grants)
            #funding_num=len(grants)

            #

            #
            # #读取学科
            # for concept in obj.get('concepts', []):
            #     if concept.get('display_name') in subjects:
            #         subject=concept['display_name']
            #         break  # 命中一次即可，避免重复写入同一条
            # try:
            #     #发表期刊
            #     journal = obj.get('primary_location').get('source').get('display_name') #读取每条数据的期刊名字
            # except:
            #     journal = None
            # #引用数量
            # citation_num = obj.get('cited_by_count')

            #
            # table[subject]['Num_of_pub']+=1
            # table[subject]['Num_of_citation']+=citation_num
            # table[subject]['Num_of_funding']+=funding_num
            # if is_funding:
            #     table[subject]['is_funding']+=1
                # print('hello')
            # journal_list[publication_year][str][subject]['total'].append(citation_num)
            # journal_list[publication_year][str][subject]['num']+=1





# for subject in table.keys():
#     table[subject]['Avg_of_citation']=table[subject]['Num_of_citation']/table[subject]['Num_of_pub']
#     table[subject]['Avg_of_funding']=table[subject]['Num_of_funding']/table[subject]['Num_of_pub']
#     table[subject]['Percent_of_funding']=table[subject]['is_funding']/table[subject]['Num_of_pub']
# # for i in journal_list.keys():
# #     for subject in subjects:
# #         journal_list[i]['fund'][subject]['average']=sum(journal_list[i]['fund'][subject]['total'])/journal_list[i]['fund'][subject]['num']
# #         journal_list[i]['nofund'][subject]['average']=sum(journal_list[i]['nofund'][subject]['total'])/journal_list[i]['nofund'][subject]['num']
# #
# # print(journal_list)
# # with open('../data/6_draw_subjects.pkl', 'wb') as f:
# #     pickle.dump(journal_list, f)
# df = pd.DataFrame.from_dict(table, orient='index')
# df.reset_index(inplace=True)
# df.rename(columns={'index': 'Subject'}, inplace=True)
#
# # 重新排列列顺序
# column_order = ['Subject', 'Num_of_pub', 'Num_of_citation', 'Num_of_funding',
#                 'is_funding', 'Avg_of_citation', 'Avg_of_funding', 'Percent_of_funding']
# df = df[column_order]
#
# # 保存为Excel
# df.to_excel('../data/7_subjects_statistics.xlsx', index=False)
# print("数据已保存到 subjects_statistics.xlsx")
#
# # 显示预览
# print("\n数据预览：")
# print(df.head())
if data_total_2:
    # 转换为 DataFrame
    df = pd.DataFrame(data_total_2)

    # 确保列顺序
    column_order = ['paper_id', 'year', 'citations', 'funded', 'num_fund',
                    'pub_year', 'paper_age', 'paper_age_sq', 'num_authors',
                    'num_institutions', 'num_references', 'num_pages', 'discipline']
    df = df[column_order]

    # # 计算需要分成几个文件
    # max_rows = 1000000  # 每个文件最大行数
    # total_rows = len(df)
    # num_files = (total_rows + max_rows - 1) // max_rows  # 向上取整
    #
    # print(f"数据总行数: {total_rows}")
    # print(f"需要分成 {num_files} 个文件")
    #
    # # 分割并保存
    # for i in range(num_files):
    #     start_idx = i * max_rows
    #     end_idx = min((i + 1) * max_rows, total_rows)
    #     df_part = df.iloc[start_idx:end_idx]
    #
    #     excel_path = f'../data/tabit_part{i + 1}.xlsx'
    #     df_part.to_excel(excel_path, index=False)
    #     print(f"已保存 {len(df_part)} 行到 {excel_path}")
if data_total_2:
    # 转换为 DataFrame
    df = pd.DataFrame(data_total_2)

    # 确保列顺序
    column_order = ['paper_id', 'year', 'citations', 'funded', 'num_fund',
                    'pub_year', 'paper_age', 'paper_age_sq', 'num_authors',
                    'num_institutions', 'num_references', 'num_pages', 'discipline']
    df = df[column_order]

    # 保存为 CSV 文件
    csv_path = '../data/tobit2_total_cut2017_2021_cita_true.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✓ 已保存 {len(df):,} 行数据到 {csv_path}")
    print(f"  数据形状: {df.shape[0]:,} 行 × {df.shape[1]} 列")
