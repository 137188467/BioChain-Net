from __future__ import annotations

from src.pipeline.infer import infer_single, load_model_from_config

CASES = [
    ("target", "收件人：陈晨，13410000548，广东省广州市天河区珠江新城华夏路16号富力盈凯广场1802", ""),
    ("ml_biz_trad", "收件人：郭靜，電話：136-1000-1918，地址：廣東省廣州市天河區珠江新城華夏路16號富力盈凱廣場1802", ""),
    ("ml_biz_unseen_ljz", "王五 13800138001 上海市浦东新区陆家嘴银城中路68号时代金融中心2201", ""),
    ("ml_biz_unseen_wj", "李明 13911112222 北京市朝阳区望京阜通东大街1号望京SOHO塔1 1205", ""),
    ("ml_park_sz", "赵敏 13722223333 广东省深圳市南山区科技园南区高新南一道9号中科大厦502", ""),
    ("ml_comm", "孙悦 13533334444 浙江省杭州市西湖区翠湖社区文三路199号1幢2单元301", ""),
    ("ml_farm", "周杰 13644445555 福建省厦门市翔安区大帽山农场创业路12号", ""),
    ("ml_cun", "吴迪 13855556666 江苏省苏州市姑苏区幸福村人民路88号", ""),
    ("ml_li", "郑强 13955557777 北京市东城区和平里北街12号3单元501", ""),
    ("ml_legal_jd", "陈晨 13410000548 广东省广州市天河区冼村街道华夏路16号富力盈凯广场1802", "冼村街道"),
    ("ml_legal_jd_trad", "陳晨 13410000548 廣東省廣州市天河區冼村街道華夏路16號富力盈凱廣場1802", "冼村街道"),
    ("ml_legal_zhen", "林华 13966667777 广东省东莞市虎门镇虎门大道88号101室", "虎门镇"),
    ("ml_legal_xiang", "张伟 13777778888 四川省成都市双流区彭镇交通路18号", "彭镇"),
    ("ml_legal_sm", "巴图 13688889999 内蒙古自治区锡林郭勒盟锡林浩特市朝克乌拉苏木12号", "朝克乌拉苏木"),
    ("hk_sub_trad", "陳大文 91234567 香港九龍油尖旺區旺角彌敦道600號12/F A室", ""),
    ("hk_sub_simp", "李小姐 61234567 香港新界西贡区将军澳唐俊街9号PopCorn 2楼", ""),
    ("mo_area_trad", "黃先生 66123456 澳門特別行政區澳門半島花地瑪堂區黑沙環馬場海邊馬路100號5樓A座", ""),
    ("tw_li_trad", "王小明 0912345678 台灣高雄市左營區福山里博愛三路190號8樓", ""),
    ("tw_park_simp", "张美 0987654321 台湾省台北市内湖区内湖科技园区瑞光路300号6楼", ""),
    ("wh_luoyu", "黄涛 13510001233 湖北省武汉市洪山区珞瑜路726号鲁巷广场写字楼1106", ""),
]


def main() -> None:
    model, dm = load_model_from_config(
        "configs/model_v4_small.yaml",
        "checkpoints/sft_v4_small_v43.pt",
        optimize_for_inference=True,
    )
    ok = 0
    for tag, txt, exp_st in CASES:
        res = infer_single(model, txt, dm.info.device)
        f = res["fields"]
        st = f["street"]
        st_ok = st == exp_st
        if st_ok:
            ok += 1
        mark = "PASS" if st_ok else "FAIL"
        print(f"[{mark}] {tag:18s} | st={st!r:14s} (exp={exp_st!r}) | dist={f['district']!r} | det={f['detail_address']!r}")
    print(f"\nTOTAL STREET CHECK: {ok}/{len(CASES)}")


if __name__ == "__main__":
    main()
