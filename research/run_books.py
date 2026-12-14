"""Execute each notebook in a separate CPU process, capturing plain Python cell output."""
import contextlib, io, json, subprocess, sys
from pathlib import Path

def execute(path):
    book=json.loads(path.read_text())
    env={"__name__":"__main__"}
    count=0
    for cell in book["cells"]:
        if cell["cell_type"]!="code":
            continue
        count+=1
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(cell["source"],str(path),"exec"),env)
        cell["execution_count"]=count
        cell["outputs"]=[dict(output_type="stream",name="stdout",text=output.getvalue())]
    path.write_text(json.dumps(book,indent=1,ensure_ascii=False)+"\n")
    print(path,count,"cells passed")

if __name__=="__main__":
    if len(sys.argv)>1:
        execute(Path(sys.argv[1]))
    else:
        for name in ("post_1/Access.ipynb","post_2/Retention.ipynb"):
            subprocess.run([sys.executable,"-m","research.run_books","research/"+name],check=True)
