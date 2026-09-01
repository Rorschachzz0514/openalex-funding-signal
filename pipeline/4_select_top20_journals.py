'''
通过excel手动选择出每个领域下引用量与发文量比值的top20%的期刊
但是由于部分期刊数量过少，我们设置了最低数量为20
当期刊总量很少的时候，20%也没有多少，因此设立数量保底
按照此规格选取的期刊已经通过人工方式筛选出来
剩下的就是基于期刊去筛选期刊下的数据
'''

#1，读取xlsx数据
import json, pathlib, tqdm
import pandas as pd

# 读取整个文件，默认读取第一个工作表
df = pd.read_excel('../data/top20_journals_manual.xlsx')
print(df.head()) # 查看前5行数据
journals=list(df['journal_name'])
print(None in journals)
'''
读取
* 2016之后
* 8个学科之中（包含Nanotechnology）
* 期刊发文数量在400篇之上的
的数据集

判断思路：如果每一条论文的发表期刊/会议在我们的期刊/会议列表里就加入，否则continue
'''
json_in_path='../data/filter_works.json'
json_out_path='../data/filter_works_top_20.json'
json_in = pathlib.Path(json_in_path)
json_out = pathlib.Path(json_out_path)
total_lines = 9556484
batch_size = 300000
bad_lines = 0
total_count=0
bad_lines   = 0
total_out   = 0
batch=[]
with open(json_in, 'r', encoding='utf-8') as fin, json_out.open('w', encoding='utf-8') as fout:
    progress = tqdm.tqdm(fin, total=total_lines, desc='处理文件中',unit='行', unit_scale=True, mininterval=0.5)


    for line in progress:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line) #读取每一条数据
            try:
                journal = obj.get('primary_location').get('source').get('display_name') #读取每条数据的期刊名字
            except:
                journal = None
            if journal in journals:
                batch.append(obj)
        except json.JSONDecodeError:
            bad_lines += 1

        # 每满 batch_size 条就 flush
        if len(batch) >= batch_size:
            for item in batch:
                print(json.dumps(item, ensure_ascii=False), file=fout)
            batch.clear()

        # 实时更新进度条后缀
        progress.set_postfix({'有效记录': f'{total_out:,}', '坏行': bad_lines})

    # 把剩余不足 batch_size 的尾巴写掉
    for item in batch:
        print(json.dumps(item, ensure_ascii=False), file=fout)

print('=' * 50)
print('处理完成!')
print(f'总解析行数: {total_lines:,}')
print(f'有效记录数: {total_out:,}')
print(f'坏行数: {bad_lines:,}')
print(f'结果已保存到: {json_out.resolve()}')
print('=' * 50)