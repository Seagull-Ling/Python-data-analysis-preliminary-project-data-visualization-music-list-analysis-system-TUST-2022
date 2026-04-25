import os
import sys
import io
import json
import base64
from datetime import datetime
from typing import Optional, List
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import squarify
from wordcloud import WordCloud
from PIL import Image
from bs4 import BeautifulSoup
import requests
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="网易云音乐数据分析系统", description="基于Python数据可视化的网易云音乐歌单分析系统", version="1.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'music_data')
IMAGE_DIR = os.path.join(BASE_DIR, 'music_image')
FONT_DIR = os.path.join(BASE_DIR, 'font_resources')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

for dir_path in [STATIC_DIR, TEMPLATES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'STSong']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False


def convert_numpy_types(obj):
    """转换numpy类型为Python原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(v) for v in obj)
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    else:
        return obj


def parse_number(num_str):
    """解析带有'万'的数字"""
    if isinstance(num_str, str):
        if '万' in num_str:
            return float(num_str.replace('万', '')) * 10000
        else:
            try:
                return float(num_str)
            except:
                return 0
    return num_str


class ChartResponse(BaseModel):
    success: bool
    message: str
    image_path: Optional[str] = None
    data: Optional[dict] = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """首页 - 总览页"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/overview")
async def get_overview():
    """获取总览数据"""
    try:
        music_list_df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                                     names=['url', 'title', 'play', 'user'], encoding='utf-8-sig',
                                     on_bad_lines='skip')
        music_detail_df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                                       on_bad_lines='skip')
        music_name_df = pd.read_csv(os.path.join(DATA_DIR, 'music_name.csv'), header=None, names=['title'],
                                     encoding='utf-8-sig', on_bad_lines='skip')

        overview = {
            "total_playlists": len(music_list_df),
            "total_songs": len(music_name_df),
            "unique_songs": len(music_name_df['title'].unique()),
            "unique_users": len(music_list_df['user'].unique()),
            "total_plays": music_list_df['play'].apply(parse_number).sum(),
            "charts": [
                {"id": "top10_songs", "name": "歌曲出现次数 Top10", "description": "统计所有歌单中歌曲出现的频率",
                 "image": "/api/images/top_10_song"},
                {"id": "top10_users", "name": "歌单贡献 UP 主 Top10", "description": "统计贡献歌单最多的用户",
                 "image": "/api/images/top_10_song_up"},
                {"id": "top10_play", "name": "欧美歌单播放 Top10", "description": "播放量最高的歌单",
                 "image": "/api/images/top_10_ea_song_playlists"},
                {"id": "top10_collection", "name": "欧美歌单收藏 Top10", "description": "收藏量最高的歌单",
                 "image": "/api/images/top_10_of_ea_song_collection"},
                {"id": "top10_comment", "name": "欧美歌单评论 Top10", "description": "评论最多的歌单",
                 "image": "/api/images/top_10_of_ea_song_comment"},
                {"id": "distribution", "name": "收藏和播放分布图", "description": "歌单数据分布情况",
                 "image": "/api/images/top_10_ea_song_playlists_distribution"},
                {"id": "tags", "name": "标签图", "description": "歌单标签分布",
                 "image": "/api/images/label_ea_song"},
                {"id": "wordcloud", "name": "词云图", "description": "歌单介绍词云",
                 "image": "/api/images/music_wordcloud"}
            ]
        }

        return JSONResponse(content={"success": True, "data": overview})
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/data/playlists")
async def get_playlists(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        keyword: Optional[str] = None,
        sort_by: Optional[str] = None
):
    """获取歌单列表数据"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                         names=['url', 'title', 'play', 'user'], encoding='utf-8-sig',
                         on_bad_lines='skip')

        df['play_num'] = df['play'].apply(parse_number)

        if keyword:
            df = df[df['title'].str.contains(keyword, case=False, na=False) |
                     df['user'].str.contains(keyword, case=False, na=False)]

        if sort_by:
            if sort_by == 'play_desc':
                df = df.sort_values('play_num', ascending=False)
            elif sort_by == 'play_asc':
                df = df.sort_values('play_num', ascending=True)

        total = len(df)
        start = (page - 1) * page_size
        end = start + page_size
        paginated = df.iloc[start:end]

        data = {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "items": paginated.to_dict('records')
        }

        return JSONResponse(content={"success": True, "data": data})
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/data/details")
async def get_details(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        keyword: Optional[str] = None,
        tag: Optional[str] = None
):
    """获取歌单详情数据"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']

        if keyword:
            df = df[df['title'].str.contains(keyword, case=False, na=False) |
                     df['description'].str.contains(keyword, case=False, na=False)]

        if tag:
            df = df[df['tag'].str.contains(tag, case=False, na=False)]

        total = len(df)
        start = (page - 1) * page_size
        end = start + page_size
        paginated = df.iloc[start:end]

        data = {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "items": paginated.to_dict('records')
        }

        return JSONResponse(content={"success": True, "data": data})
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/data/tags")
async def get_tags():
    """获取所有标签"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        all_tags = []
        for tags_str in df[1].dropna():
            tags = tags_str.split('-')
            all_tags.extend(tags)

        tag_counts = pd.Series(all_tags).value_counts().to_dict()
        tags_list = [{"name": k, "count": v} for k, v in tag_counts.items()]

        return JSONResponse(content={"success": True, "data": tags_list})
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/top10_songs")
async def generate_top10_songs(chart_type: str = Query("bar", enum=["bar", "line", "pie", "horizontal_bar"])):
    """生成歌曲出现次数 Top10 图表"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, names=['title'],
                         encoding='utf-8-sig', usecols=[0])

        place_message = df.groupby(['title'])
        place_com = place_message['title'].agg(['count'])
        place_com.reset_index(inplace=True)
        dom = place_com.sort_values('count', ascending=False)[0:10]

        names = list(dom['title'])
        nums = list(dom['count'])

        fig, ax = plt.subplots(figsize=(14, 8), dpi=100)
        ax.patch.set_color('white')

        if chart_type == 'horizontal_bar':
            names.reverse()
            nums.reverse()
            colors = plt.cm.Blues(np.linspace(0.4, 0.8, 10))
            bars = ax.barh(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单歌曲 TOP10', fontsize=16, fontweight='light')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(num + 0.5, i, str(num), va='center')
        elif chart_type == 'bar':
            colors = plt.cm.Blues(np.linspace(0.4, 0.8, 10))
            bars = ax.bar(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单歌曲 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for bar, num in zip(bars, nums):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        str(num), ha='center')
        elif chart_type == 'line':
            ax.plot(names, nums, marker='o', linewidth=2, color='#1f77b4')
            ax.fill_between(names, nums, alpha=0.3, color='#1f77b4')
            ax.set_title('网易云音乐欧美歌单歌曲 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(i, num + 1, str(num), ha='center')
        elif chart_type == 'pie':
            ax.pie(nums, labels=names, autopct='%1.1f%%', startangle=90)
            ax.set_title('网易云音乐欧美歌单歌曲 TOP10', fontsize=16, fontweight='light')

        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'top_10_song_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/top_10_song_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/top10_users")
async def generate_top10_users(chart_type: str = Query("bar", enum=["bar", "line", "pie", "horizontal_bar"])):
    """生成歌单贡献 UP 主 Top10 图表"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                         names=['url', 'title', 'play', 'user'], encoding='utf-8-sig', on_bad_lines='skip')

        user_counts = df.groupby('user').size().sort_values(ascending=False).head(10)
        names = list(user_counts.index)
        nums = list(user_counts.values)

        fig, ax = plt.subplots(figsize=(14, 8), dpi=100)
        ax.patch.set_color('white')

        if chart_type == 'horizontal_bar':
            names.reverse()
            nums.reverse()
            colors = plt.cm.Purples(np.linspace(0.4, 0.8, 10))
            bars = ax.barh(names, nums, color=colors, alpha=0.8)
            ax.set_title('歌单贡献UP主 TOP10', fontsize=16, fontweight='light')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(num + 0.1, i, str(num), va='center')
        elif chart_type == 'bar':
            colors = plt.cm.Purples(np.linspace(0.4, 0.8, 10))
            bars = ax.bar(names, nums, color=colors, alpha=0.8)
            ax.set_title('歌单贡献UP主 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for bar, num in zip(bars, nums):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        str(num), ha='center')
        elif chart_type == 'line':
            ax.plot(names, nums, marker='o', linewidth=2, color='#9467bd')
            ax.fill_between(names, nums, alpha=0.3, color='#9467bd')
            ax.set_title('歌单贡献UP主 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
        elif chart_type == 'pie':
            ax.pie(nums, labels=names, autopct='%1.1f%%', startangle=90)
            ax.set_title('歌单贡献UP主 TOP10', fontsize=16, fontweight='light')

        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'top_10_song_up_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/top_10_song_up_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/top10_play")
async def generate_top10_play(chart_type: str = Query("bar", enum=["bar", "line", "pie", "horizontal_bar"])):
    """生成欧美歌单播放 Top10 图表"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']
        df['play_num'] = df['play'].apply(parse_number)

        sorted_df = df.sort_values('play_num', ascending=False).head(10)
        names = list(sorted_df['title'])
        nums = list(sorted_df['play_num'])

        fig, ax = plt.subplots(figsize=(16, 8), dpi=100)
        ax.patch.set_color('white')

        if chart_type == 'horizontal_bar':
            names.reverse()
            nums.reverse()
            colors = plt.cm.Reds(np.linspace(0.4, 0.8, 10))
            bars = ax.barh(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单播放 TOP10', fontsize=16, fontweight='light')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(num + max(nums) * 0.01, i, f'{num / 10000:.1f}万', va='center')
        elif chart_type == 'bar':
            colors = plt.cm.Reds(np.linspace(0.4, 0.8, 10))
            bars = ax.bar(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单播放 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for bar, num in zip(bars, nums):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(nums) * 0.01,
                        f'{num / 10000:.1f}万', ha='center')
        elif chart_type == 'line':
            ax.plot(names, nums, marker='o', linewidth=2, color='#d62728')
            ax.fill_between(names, nums, alpha=0.3, color='#d62728')
            ax.set_title('网易云音乐欧美歌单播放 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
        elif chart_type == 'pie':
            ax.pie(nums, labels=[n[:15] + '...' if len(n) > 15 else n for n in names],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title('网易云音乐欧美歌单播放 TOP10', fontsize=16, fontweight='light')

        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'top_10_ea_song_playlists_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/top_10_ea_song_playlists_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/top10_collection")
async def generate_top10_collection(chart_type: str = Query("bar", enum=["bar", "line", "pie", "horizontal_bar"])):
    """生成欧美歌单收藏 Top10 图表"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']
        df['collection_num'] = df['collection'].apply(parse_number)

        sorted_df = df.sort_values('collection_num', ascending=False).head(10)
        names = list(sorted_df['title'])
        nums = list(sorted_df['collection_num'])

        fig, ax = plt.subplots(figsize=(16, 8), dpi=100)
        ax.patch.set_color('white')

        if chart_type == 'horizontal_bar':
            names.reverse()
            nums.reverse()
            colors = plt.cm.Greens(np.linspace(0.4, 0.8, 10))
            bars = ax.barh(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单收藏 TOP10', fontsize=16, fontweight='light')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(num + max(nums) * 0.01, i, f'{num / 10000:.1f}万' if num > 10000 else str(int(num)),
                        va='center')
        elif chart_type == 'bar':
            colors = plt.cm.Greens(np.linspace(0.4, 0.8, 10))
            bars = ax.bar(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单收藏 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for bar, num in zip(bars, nums):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(nums) * 0.01,
                        f'{num / 10000:.1f}万' if num > 10000 else str(int(num)), ha='center')
        elif chart_type == 'line':
            ax.plot(names, nums, marker='o', linewidth=2, color='#2ca02c')
            ax.fill_between(names, nums, alpha=0.3, color='#2ca02c')
            ax.set_title('网易云音乐欧美歌单收藏 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
        elif chart_type == 'pie':
            ax.pie(nums, labels=[n[:15] + '...' if len(n) > 15 else n for n in names],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title('网易云音乐欧美歌单收藏 TOP10', fontsize=16, fontweight='light')

        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'top_10_of_ea_song_collection_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/top_10_of_ea_song_collection_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/top10_comment")
async def generate_top10_comment(chart_type: str = Query("bar", enum=["bar", "line", "pie", "horizontal_bar"])):
    """生成欧美歌单评论 Top10 图表"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']
        df['comments_num'] = df['comments'].apply(parse_number)

        sorted_df = df.sort_values('comments_num', ascending=False).head(10)
        names = list(sorted_df['title'])
        nums = list(sorted_df['comments_num'])

        fig, ax = plt.subplots(figsize=(16, 8), dpi=100)
        ax.patch.set_color('white')

        if chart_type == 'horizontal_bar':
            names.reverse()
            nums.reverse()
            colors = plt.cm.Oranges(np.linspace(0.4, 0.8, 10))
            bars = ax.barh(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单评论 TOP10', fontsize=16, fontweight='light')
            for i, (name, num) in enumerate(zip(names, nums)):
                ax.text(num + max(nums) * 0.01, i, f'{int(num)}', va='center')
        elif chart_type == 'bar':
            colors = plt.cm.Oranges(np.linspace(0.4, 0.8, 10))
            bars = ax.bar(names, nums, color=colors, alpha=0.8)
            ax.set_title('网易云音乐欧美歌单评论 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
            for bar, num in zip(bars, nums):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(nums) * 0.01,
                        f'{int(num)}', ha='center')
        elif chart_type == 'line':
            ax.plot(names, nums, marker='o', linewidth=2, color='#ff7f0e')
            ax.fill_between(names, nums, alpha=0.3, color='#ff7f0e')
            ax.set_title('网易云音乐欧美歌单评论 TOP10', fontsize=16, fontweight='light')
            plt.xticks(rotation=45, ha='right')
        elif chart_type == 'pie':
            ax.pie(nums, labels=[n[:15] + '...' if len(n) > 15 else n for n in names],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title('网易云音乐欧美歌单评论 TOP10', fontsize=16, fontweight='light')

        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'top_10_of_ea_song_comment_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/top_10_of_ea_song_comment_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/distribution")
async def generate_distribution(chart_type: str = Query("histogram", enum=["histogram", "box", "scatter"])):
    """生成收藏和播放分布图"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']
        df['play_num'] = df['play'].apply(parse_number)
        df['collection_num'] = df['collection'].apply(parse_number)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=100)

        if chart_type == 'histogram':
            axes[0].hist(df['play_num'].dropna(), bins=30, color='#1f77b4', alpha=0.7, edgecolor='black')
            axes[0].set_title('播放量分布', fontsize=14)
            axes[0].set_xlabel('播放量')
            axes[0].set_ylabel('歌单数量')
            axes[0].tick_params(axis='x', rotation=45)

            axes[1].hist(df['collection_num'].dropna(), bins=30, color='#2ca02c', alpha=0.7, edgecolor='black')
            axes[1].set_title('收藏量分布', fontsize=14)
            axes[1].set_xlabel('收藏量')
            axes[1].set_ylabel('歌单数量')
            axes[1].tick_params(axis='x', rotation=45)
        elif chart_type == 'box':
            axes[0].boxplot(df['play_num'].dropna())
            axes[0].set_title('播放量箱线图', fontsize=14)
            axes[0].set_ylabel('播放量')

            axes[1].boxplot(df['collection_num'].dropna())
            axes[1].set_title('收藏量箱线图', fontsize=14)
            axes[1].set_ylabel('收藏量')
        elif chart_type == 'scatter':
            axes[0].scatter(df['play_num'], df['collection_num'], alpha=0.5, color='#9467bd')
            axes[0].set_title('播放量 vs 收藏量', fontsize=14)
            axes[0].set_xlabel('播放量')
            axes[0].set_ylabel('收藏量')

            axes[1].scatter(df['play_num'], df['songs'].apply(parse_number), alpha=0.5, color='#ff7f0e')
            axes[1].set_title('播放量 vs 歌曲数', fontsize=14)
            axes[1].set_xlabel('播放量')
            axes[1].set_ylabel('歌曲数')

        for ax in axes:
            ax.spines['right'].set_color('none')
            ax.spines['top'].set_color('none')

        output_path = os.path.join(IMAGE_DIR, 'distribution_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        stats = {
            "play_stats": convert_numpy_types(df['play_num'].describe().to_dict()),
            "collection_stats": convert_numpy_types(df['collection_num'].describe().to_dict())
        }

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/distribution_api",
            "data": stats
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/tags")
async def generate_tags_chart():
    """生成标签图"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')

        tags = []
        for tags_str in df[1].dropna():
            tag_list = tags_str.split('-')
            tags.extend(tag_list)

        tag_counts = pd.Series(tags).value_counts().head(10)
        names = list(tag_counts.index)
        nums = list(tag_counts.values)

        fig, ax = plt.subplots(figsize=(12, 8), dpi=100)

        colors = ['#993333', '#CC9966', '#333333', '#663366', '#003366',
                  '#009966', '#FF6600', '#FF0033', '#009999', '#333366']

        squarify.plot(sizes=nums, label=names, color=colors, alpha=0.8,
                      value=nums, edgecolor='white', linewidth=2, ax=ax)

        ax.set_title('网易云音乐欧美歌单标签图', fontsize=16, fontweight='light')
        plt.axis('off')

        output_path = os.path.join(IMAGE_DIR, 'label_ea_song_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        chart_data = {"names": names, "values": convert_numpy_types(nums)}

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/label_ea_song_api",
            "data": chart_data
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/charts/wordcloud")
async def generate_wordcloud():
    """生成词云图"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                         on_bad_lines='skip')
        descriptions = df[2].dropna().tolist()

        text = ' '.join(str(desc) for desc in descriptions)

        font_path = os.path.join(FONT_DIR, 'STZHONGS.ttf')
        if not os.path.exists(font_path):
            font_path = None

        try:
            background_path = os.path.join(IMAGE_DIR, 'background_image.jpg')
            mask = np.array(Image.open(background_path))
        except:
            mask = None

        wordcloud = WordCloud(
            font_path=font_path,
            background_color='white',
            width=1600,
            height=800,
            max_words=200,
            max_font_size=150,
            mask=mask
        ).generate(text)

        fig, ax = plt.subplots(figsize=(16, 8), dpi=100)
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.set_title('歌单介绍词云图', fontsize=16, fontweight='light')
        plt.axis('off')

        output_path = os.path.join(IMAGE_DIR, 'music_wordcloud_api.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        word_freq = dict(wordcloud.words_)
        top_words = dict(sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:20])

        return JSONResponse(content={
            "success": True,
            "message": "图表生成成功",
            "image_path": "/api/images/music_wordcloud_api",
            "data": {"top_words": top_words}
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/images/{image_name}")
async def get_image(image_name: str):
    """获取图片"""
    image_path = os.path.join(IMAGE_DIR, f"{image_name}.png")
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(image_path, media_type="image/png")


@app.get("/api/export")
async def export_data(format_type: str = Query("csv", enum=["csv", "excel", "json"]),
                       data_type: str = Query("all", enum=["all", "playlists", "details", "songs"])):
    """导出数据"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if data_type == "playlists" or data_type == "all":
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                             names=['url', 'title', 'play', 'user'], encoding='utf-8-sig', on_bad_lines='skip')
        elif data_type == "details":
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                             on_bad_lines='skip')
            df.columns = ['title', 'tag', 'description', 'collection', 'play', 'songs', 'comments']
        elif data_type == "songs":
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_name.csv'), header=None, names=['title'],
                             encoding='utf-8-sig', on_bad_lines='skip')

        export_dir = os.path.join(BASE_DIR, 'exports')
        os.makedirs(export_dir, exist_ok=True)

        if format_type == "csv":
            filename = f"{data_type}_data_{timestamp}.csv"
            filepath = os.path.join(export_dir, filename)
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
        elif format_type == "excel":
            filename = f"{data_type}_data_{timestamp}.xlsx"
            filepath = os.path.join(export_dir, filename)
            df.to_excel(filepath, index=False)
        elif format_type == "json":
            filename = f"{data_type}_data_{timestamp}.json"
            filepath = os.path.join(export_dir, filename)
            df.to_json(filepath, orient='records', force_ascii=False)

        return JSONResponse(content={
            "success": True,
            "message": "数据导出成功",
            "filename": filename,
            "download_url": f"/api/download/{filename}"
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """下载文件"""
    export_dir = os.path.join(BASE_DIR, 'exports')
    filepath = os.path.join(export_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(filepath, filename=filename)


@app.post("/api/export/pdf")
async def export_pdf():
    """导出PDF报告"""
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_dir = os.path.join(BASE_DIR, 'exports')
        os.makedirs(export_dir, exist_ok=True)
        pdf_path = os.path.join(export_dir, f"report_{timestamp}.pdf")

        doc = SimpleDocTemplate(pdf_path, pagesize=A4, rightMargin=30, leftMargin=30, topMargin=30,
                                bottomMargin=18)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('CustomTitle', parent=styles['Title'], fontSize=18, spaceAfter=12,
                                      textColor=colors.HexColor('#1a5276'))
        section_style = ParagraphStyle('CustomSection', parent=styles['Heading2'], fontSize=14, spaceBefore=10,
                                        spaceAfter=6, textColor=colors.HexColor('#2874a6'))
        normal_style = ParagraphStyle('CustomNormal', parent=styles['Normal'], fontSize=10, leading=14,
                                       spaceAfter=6)

        story = []

        story.append(Paragraph("网易云音乐歌单分析报告", title_style))
        story.append(Spacer(1, 20))
        story.append(Paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
        story.append(Spacer(1, 20))

        try:
            music_list_df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                                         names=['url', 'title', 'play', 'user'], encoding='utf-8-sig',
                                         on_bad_lines='skip')
            music_detail_df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None,
                                           encoding='utf-8-sig', on_bad_lines='skip')
            music_name_df = pd.read_csv(os.path.join(DATA_DIR, 'music_name.csv'), header=None, names=['title'],
                                         encoding='utf-8-sig', on_bad_lines='skip')

            story.append(Paragraph("一、数据概览", section_style))
            story.append(Spacer(1, 10))

            overview_data = [
                ["指标", "数值"],
                ["总歌单数", str(len(music_list_df))],
                ["总歌曲数", str(len(music_name_df))],
                ["唯一歌曲数", str(len(music_name_df['title'].unique()))],
                ["贡献用户数", str(len(music_list_df['user'].unique()))],
            ]

            overview_table = Table(overview_data, colWidths=[2.5 * inch, 2 * inch])
            overview_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2874a6')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#eaf2f8')),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#aed6f1')),
            ]))
            story.append(overview_table)
            story.append(Spacer(1, 20))

            story.append(Paragraph("二、核心图表", section_style))
            story.append(Spacer(1, 10))

            chart_files = [
                ('top_10_song.png', '歌曲出现次数 Top10'),
                ('top_10_song_up.png', '歌单贡献 UP 主 Top10'),
                ('top_10_ea_song_playlists.png', '欧美歌单播放 Top10'),
                ('label_ea_song.png', '歌单标签图'),
            ]

            for chart_file, chart_title in chart_files:
                chart_path = os.path.join(IMAGE_DIR, chart_file)
                if os.path.exists(chart_path):
                    story.append(Paragraph(chart_title, normal_style))
                    story.append(Spacer(1, 5))
                    try:
                        img = Image(chart_path, width=6 * inch, height=3 * inch)
                        story.append(img)
                    except Exception as e:
                        story.append(Paragraph(f"图表加载失败: {str(e)}", normal_style))
                    story.append(Spacer(1, 15))

        except Exception as e:
            story.append(Paragraph(f"数据处理出错: {str(e)}", normal_style))

        story.append(Paragraph("报告结束", normal_style))

        doc.build(story)

        return JSONResponse(content={
            "success": True,
            "message": "PDF报告生成成功",
            "filename": f"report_{timestamp}.pdf",
            "download_url": f"/api/download/report_{timestamp}.pdf"
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.get("/api/search")
async def search_data(
        keyword: str,
        search_type: str = Query("all", enum=["all", "songs", "playlists", "users", "tags"])
):
    """搜索功能"""
    try:
        results = {}

        if search_type in ["all", "songs"]:
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_name.csv'), header=None, names=['title'],
                             encoding='utf-8-sig', on_bad_lines='skip')
            matches = df[df['title'].str.contains(keyword, case=False, na=False)]
            song_counts = matches['title'].value_counts().head(20).to_dict()
            results["songs"] = [{"title": k, "count": convert_numpy_types(v)} for k, v in song_counts.items()]

        if search_type in ["all", "playlists"]:
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                             names=['url', 'title', 'play', 'user'], encoding='utf-8-sig', on_bad_lines='skip')
            matches = df[df['title'].str.contains(keyword, case=False, na=False)]
            results["playlists"] = convert_numpy_types(matches.head(20).to_dict('records'))

        if search_type in ["all", "users"]:
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                             names=['url', 'title', 'play', 'user'], encoding='utf-8-sig', on_bad_lines='skip')
            matches = df[df['user'].str.contains(keyword, case=False, na=False)]
            user_counts = matches['user'].value_counts().head(20).to_dict()
            results["users"] = [{"name": k, "count": convert_numpy_types(v)} for k, v in user_counts.items()]

        if search_type in ["all", "tags"]:
            df = pd.read_csv(os.path.join(DATA_DIR, 'music_detail.csv'), header=None, encoding='utf-8-sig',
                             on_bad_lines='skip')
            matches = df[df[1].str.contains(keyword, case=False, na=False)]
            results["tags"] = convert_numpy_types(matches.head(20).to_dict('records'))

        return JSONResponse(content={
            "success": True,
            "data": results
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/crawl/index")
async def crawl_index_page(
    pages: int = Query(1, ge=1, le=10, description="爬取的页数（每页35个歌单）"),
    category: str = Query("欧美", description="歌单分类")
):
    """获取歌单索引页信息（功能A）"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 6.1; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) '
                          'Chrome/63.0.3239.132 Safari/537.36 '
        }

        playlists = []
        count = 0

        for i in range(0, pages * 35, 35):
            time.sleep(1)

            url = f'https://music.163.com/discover/playlist/?cat={category}&order=hot&limit=35&offset={i}'
            response = requests.get(url=url, headers=headers)
            html = response.text
            soup = BeautifulSoup(html, 'html.parser')

            ids = soup.select('.dec a')
            lis = soup.select('#m-pl-container li')

            for j in range(len(lis)):
                try:
                    playlist_url = ids[j]['href']
                    title = ids[j]['title'].replace(',', '，')
                    play = lis[j].select('.nb')[0].get_text()
                    user = lis[j].select('p')[1].select('a')[0].get_text()

                    playlists.append({
                        "url": playlist_url,
                        "title": title,
                        "play": play,
                        "user": user
                    })

                    with open(os.path.join(DATA_DIR, 'music_list.csv'), 'a+', encoding='utf-8-sig') as f:
                        f.write(playlist_url + ',' + title + ',' + play + ',' + user + '\n')

                    count += 1
                except Exception as e:
                    continue

        return JSONResponse(content={
            "success": True,
            "message": f"成功爬取 {count} 个歌单索引信息",
            "count": count,
            "playlists": playlists[:10]
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


@app.post("/api/crawl/detail")
async def crawl_detail_page(
    limit: int = Query(5, ge=1, le=20, description="爬取的歌单数量")
):
    """获取歌单详情页信息（功能B）"""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'music_list.csv'), header=None,
                         names=['url', 'title', 'play', 'user'], encoding='utf-8-sig', on_bad_lines='skip')

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 6.1; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) '
                          'Chrome/63.0.3239.132 Safari/537.36 '
        }

        details = []
        songs = []
        count = 0

        for idx, row in df.head(limit).iterrows():
            try:
                time.sleep(1.5)

                url = 'https://music.163.com' + row['url']
                response = requests.get(url=url, headers=headers)
                html = response.text
                soup = BeautifulSoup(html, 'html.parser')

                title = soup.select('h2')[0].get_text().replace(',', '，')

                tags = []
                tags_message = soup.select('.u-tag i')
                for p in tags_message:
                    tags.append(p.get_text())

                if len(tags) > 1:
                    tag = '-'.join(tags)
                elif len(tags) == 1:
                    tag = tags[0]
                else:
                    tag = '无'

                if soup.select('#album-desc-more'):
                    text = soup.select('#album-desc-more')[0].get_text().replace('\n', '').replace(',', '，')
                else:
                    text = '无'

                try:
                    collection = soup.select('#content-operation i')[1].get_text().replace('(', '').replace(')', '')
                except:
                    collection = '0'

                try:
                    play = soup.select('.s-fc6')[0].get_text()
                except:
                    play = '0'

                try:
                    songs_count = soup.select('#playlist-track-count')[0].get_text()
                except:
                    songs_count = '0'

                try:
                    comments = soup.select('#cnt_comment_count')[0].get_text()
                except:
                    comments = '0'

                detail = {
                    "title": title,
                    "tag": tag,
                    "description": text[:100] + "..." if len(text) > 100 else text,
                    "collection": collection,
                    "play": play,
                    "songs": songs_count,
                    "comments": comments
                }
                details.append(detail)

                with open(os.path.join(DATA_DIR, 'music_detail.csv'), 'a+', encoding='utf-8-sig') as f:
                    f.write(title + ',' + tag + ',' + text + ',' + collection + ',' + play + ',' + songs_count + ',' + comments + '\n')

                li = soup.select('.f-hide li a')
                for j in li:
                    song_name = j.get_text()
                    songs.append(song_name)
                    with open(os.path.join(DATA_DIR, 'music_name.csv'), 'a+', encoding='utf-8-sig') as f:
                        f.write(song_name + '\n')

                count += 1
            except Exception as e:
                continue

        return JSONResponse(content={
            "success": True,
            "message": f"成功爬取 {count} 个歌单详情，共 {len(songs)} 首歌曲",
            "count": count,
            "songs_count": len(songs),
            "details": details[:5]
        })
    except Exception as e:
        return JSONResponse(content={"success": False, "message": str(e)}, status_code=500)


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
