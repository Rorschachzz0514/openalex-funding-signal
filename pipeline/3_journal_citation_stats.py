# "primary_location": {
#     "source": {
#         "id": "https://openalex.org/S46058472",
#         "issn_l": "0022-2836",
#         "issn": [
#             "0022-2836",
#             "1089-8638"
#         ],
#         "display_name": "Journal of Molecular Biology",
#         "publisher": "Elsevier BV",
#         "host_organization": "https://openalex.org/P4310320990",
#         "host_organization_name": "Elsevier BV",
#         "host_organization_lineage": [
#             "https://openalex.org/P4310320990"
#         ],
#         "host_organization_lineage_names": [
#             "Elsevier BV"
#         ],
#         "is_oa": false,
#         "is_in_doaj": false,
#         "is_core": true,
#         "type": "journal",
#         "type_id": "https://openalex.org/source-types/journal"
#     }

#  "cited_by_count": 543,

# 1,统计每个学科都有哪些期刊，primary_location -> display_name
# 2,统计每个论文A被引用的数量， cited_by_count
# 3,设计数据结构

import pathlib
import pandas as pd
import json, pathlib, tqdm
import pickle
import csv
'''
之前的筛选条件：
* 2016年之后
* 8个学科之中（包含Nanotechnology）
-------------------------------
这次增加的筛选条件

* 剔除Nanotechnology
* 期刊发文数量400篇之上

这次是对期刊的筛选，后面直接根据期刊筛选即可，因为期刊确定，主题也确定了
'''
subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science'}
#计算每篇期刊的引用量
journals_citation_num = {
    "Mathematics": {},
    "Physics": {},
    "Computer science": {},
    "Engineering": {},
    "Medicine": {},
    "Chemistry": {},
    "Environmental science": {},
    #"Nanotechnology": {}
}
#计算每篇期刊的论文量
journals_num = {
    "Mathematics": {},
    "Physics": {},
    "Computer science": {},
    "Engineering": {},
    "Medicine": {},
    "Chemistry": {},
    "Environmental science": {},
    #"Nanotechnology": {}
}
subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
            'Medicine', 'Chemistry', 'Environmental science'}
#journals_data["Mathematics"]["Journal of ACM"] = 15000
file_path = pathlib.Path('../data/filter_works.json')
total_lines = 9556484
batch_size = 300000
bad_lines = 0
total_count=0
with open(file_path, 'r', encoding='utf-8') as f:
    progress = tqdm.tqdm(f, total=total_lines, desc='处理文件中',unit='行', unit_scale=True, mininterval=0.5)
    for line in progress:
        line = line.strip()
        total_count += 1
        # if total_count == 100:
        #     break
        #print(total_count)
        if not line:
            continue
        try:
            obj = json.loads(line)
            try:
                journal = obj.get('primary_location').get('source').get('display_name')
            except:
                journal = None
            subject_list=[]
            for concept in obj['concepts']:
                subject_list.append(concept.get('display_name'))
                #subject = concept.get('display_name')

            subject_is_in_subject_list=False

            for subject in subjects:
                if subject in subject_list:
                    subject_is_in_subject_list=True
                    break
            if subject_is_in_subject_list:
                citation_num=obj.get('cited_by_count')
                if journal in journals_citation_num[subject].keys():
                    journals_citation_num[subject][journal]+= citation_num
                else:
                    journals_citation_num[subject][journal]=citation_num

                if journal in journals_num[subject].keys():
                    journals_num[subject][journal]+=1
                else:
                    journals_num[subject][journal]=1
            # 只要 concepts 里出现任一目标学科且 score>0.7 就保留
            # for concept in obj.get('concepts', []):
            #     if concept.get('display_name') in subjects and concept.get('score', 0) > 0.7:
            #         batch.append(obj)
            #         total_out += 1
            #         break          # 命中一次即可，避免重复写入同一条
        except json.JSONDecodeError:
            print(f"第 {total_count} 行 JSON 解析错误: {e}")
            print(f"问题行内容: {line[:100]}...")  # 显示前100个字符
            bad_lines += 1
            continue


def save_to_csv(journals_citation_num,journals_num, filename="journals.csv"):
    rows = []
    # for field, journals in data.items():
    #     for journal, citations in journals.items():
    #         rows.append([field, journal, citations])
    for ((field1, citation_num_of_journals), (field2, num_of_journals)) in zip(journals_citation_num.items(), journals_num.items()):
        for ((journal1,citation_num_of_journal),(journal2,num_of_journal)) in zip(citation_num_of_journals.items(), num_of_journals.items()):
            print(field1)
            print(field2)
            print(journal1)
            print(journal2)
            print(citation_num_of_journal)
            print(num_of_journal)

            if num_of_journal > 400:
                rows.append([field1,journal1,citation_num_of_journal,num_of_journal,citation_num_of_journal/num_of_journal])

    with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(["学科", "期刊名称", "期刊引用数量","期刊数量","期刊引用数量/期刊数量"])
        writer.writerows(rows)

    print(f"数据已保存到 {filename}")

# def save_to_pickle(data, filename):
#     with open(filename, 'wb') as f:
#         pickle.dump(data, f)

#save_to_pickle(journals_citation_num, "../data/journals_citation_num_1.pickle")
save_to_csv(journals_citation_num, journals_num,"../data/citation_per_journal.csv")
