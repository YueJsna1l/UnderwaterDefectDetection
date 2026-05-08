import json
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pycocotools.coco import COCO

class CocoSubsetBuilder:
    def __init__(self, root):
        self.root = root
        self.root.title("COCO 数据集类别筛选工具")
        self.root.geometry("600x500")

        # 文件路径
        self.input_json_path = ""
        self.output_json_path = ""

        # 类别数据
        self.coco = None
        self.cat_names = []          # 所有类别名称列表
        self.cat_id_to_name = {}     # id -> name
        self.check_vars = []         # 每个类别对应的 BooleanVar

        # 创建界面
        self.create_widgets()

    def create_widgets(self):
        # 第一行：打开文件按钮
        frame_file = ttk.Frame(self.root)
        frame_file.pack(pady=10, padx=10, fill=tk.X)

        btn_open = ttk.Button(frame_file, text="打开 coco-labels.json", command=self.load_json)
        btn_open.pack(side=tk.LEFT, padx=5)

        self.lbl_file = ttk.Label(frame_file, text="未选择文件", foreground="gray")
        self.lbl_file.pack(side=tk.LEFT, padx=10)

        # 类别列表区域（带滚动条）
        frame_list = ttk.LabelFrame(self.root, text="请勾选需要保留的类别（可多选）")
        frame_list.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(frame_list)
        scrollbar = ttk.Scrollbar(frame_list, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 底部按钮：生成子集
        frame_bottom = ttk.Frame(self.root)
        frame_bottom.pack(pady=10, fill=tk.X)

        btn_generate = ttk.Button(frame_bottom, text="生成子集 JSON", command=self.generate_subset)
        btn_generate.pack(pady=5)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def load_json(self):
        """加载 COCO JSON 文件，并在界面中显示所有类别"""
        file_path = filedialog.askopenfilename(
            title="选择 coco-labels.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not file_path:
            return

        try:
            # 加载 COCO 数据
            self.coco = COCO(file_path)
            categories = self.coco.loadCats(self.coco.getCatIds())
            self.cat_names = [cat['name'] for cat in categories]
            self.cat_id_to_name = {cat['id']: cat['name'] for cat in categories}

            # 清空旧的复选框
            for widget in self.scrollable_frame.winfo_children():
                widget.destroy()
            self.check_vars.clear()

            # 创建新的复选框
            for cat_name in self.cat_names:
                var = tk.BooleanVar()
                chk = ttk.Checkbutton(self.scrollable_frame, text=cat_name, variable=var)
                chk.pack(anchor=tk.W, padx=20, pady=2)
                self.check_vars.append(var)

            self.input_json_path = file_path
            self.lbl_file.config(text=os.path.basename(file_path), foreground="black")
            self.status_var.set(f"已加载 {len(self.cat_names)} 个类别，请勾选需要保留的类别")
            messagebox.showinfo("加载成功", f"共发现 {len(self.cat_names)} 个类别，请勾选需要保留的类别")

        except Exception as e:
            messagebox.showerror("加载错误", f"无法解析 JSON 文件：{str(e)}")
            self.status_var.set("加载失败")

    def generate_subset(self):
        """根据用户勾选的类别，生成新的 COCO JSON 子集"""
        if not self.coco:
            messagebox.showwarning("警告", "请先加载 coco-labels.json 文件")
            return

        # 获取用户选择的类别名称
        selected_names = []
        for idx, var in enumerate(self.check_vars):
            if var.get():
                selected_names.append(self.cat_names[idx])

        if not selected_names:
            messagebox.showwarning("警告", "请至少勾选一个要保留的类别")
            return

        # 根据类别名称获取对应的 category id
        cat_ids = []
        for cat in self.coco.loadCats(self.coco.getCatIds()):
            if cat['name'] in selected_names:
                cat_ids.append(cat['id'])

        # 获取包含这些类别中至少一个的所有图片 id
        img_ids = set()
        for cat_id in cat_ids:
            img_ids.update(self.coco.getImgIds(catIds=[cat_id]))

        if not img_ids:
            messagebox.showwarning("警告", "没有找到任何包含所选类别的图片")
            return

        # 构建新数据集结构
        new_dataset = {
            "info": self.coco.dataset.get("info", {}),
            "licenses": self.coco.dataset.get("licenses", []),
            "categories": [cat for cat in self.coco.dataset["categories"] if cat["id"] in cat_ids],
            "images": self.coco.loadImgs(list(img_ids)),
            "annotations": []
        }

        # 筛选标注
        for ann in self.coco.dataset["annotations"]:
            if ann["category_id"] in cat_ids and ann["image_id"] in img_ids:
                new_dataset["annotations"].append(ann)

        # 选择输出文件路径
        output_path = filedialog.asksaveasfilename(
            title="保存子集 JSON 文件",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not output_path:
            return

        try:
            with open(output_path, 'w') as f:
                json.dump(new_dataset, f, indent=2)
            self.output_json_path = output_path
            self.status_var.set(f"子集已生成：{os.path.basename(output_path)}（图片数：{len(img_ids)}，标注数：{len(new_dataset['annotations'])}）")
            messagebox.showinfo("完成", f"子集已保存至：{output_path}\n\n图片数量：{len(img_ids)}\n标注数量：{len(new_dataset['annotations'])}")
        except Exception as e:
            messagebox.showerror("保存错误", f"无法保存文件：{str(e)}")
            self.status_var.set("保存失败")

if __name__ == "__main__":
    # 用于筛选需要的数据集
    root = tk.Tk()
    app = CocoSubsetBuilder(root)
    root.mainloop()