import json, pathlib, tqdm

def load_txt_to_jsonl_streaming(txt_path: str, jsonl_path: str, batch_size: int = 100):
    """
    流式过滤 OpenAlex works.txt，每攒够 batch_size 条就追加写入 jsonl，防止内存爆掉。
    输出格式：JSON Lines（每行一条 JSON）

    """
    subjects = {'Mathematics', 'Physics', 'Computer science', 'Engineering',
                'Medicine', 'Chemistry', 'Environmental science', 'Nanotechnology'}

    txt_file  = pathlib.Path(txt_path)
    jsonl_file = pathlib.Path(jsonl_path)

    # 先统计总行数，仅用于进度条
    total_lines = 262630159
    print(f'文件总行数: {total_lines:,}')

    bad_lines   = 0
    total_out   = 0
    batch       = []

    with txt_file.open(encoding='utf-8') as fin, \
         jsonl_file.open('w', encoding='utf-8') as fout:

        progress = tqdm.tqdm(fin, total=total_lines, desc='处理文件中',
                             unit='行', unit_scale=True, mininterval=0.5)

        for line in progress:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                # 只要 concepts 里出现任一目标学科且 score>0.7 就保留
                for concept in obj.get('concepts', []):
                    if concept.get('display_name') in subjects and concept.get('score', 0) > 0.7 and obj.get('publication_year')>2016:
                        batch.append(obj)
                        total_out += 1
                        break          # 命中一次即可，避免重复写入同一条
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

    print('='*50)
    print('处理完成!')
    print(f'总解析行数: {total_lines:,}')
    print(f'有效记录数: {total_out:,}')
    print(f'坏行数: {bad_lines:,}')
    print(f'结果已保存到: {jsonl_file.resolve()}')
    print('='*50)


if __name__ == '__main__':
    load_txt_to_jsonl_streaming(
        txt_path  = '/data/openalex/jsonl/works.txt',
        jsonl_path= '../data/filter_works.json',
        batch_size= 300000          # 可调，想更快可加大到 1000
    )