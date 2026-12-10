/**
 * Text normalization utilities ported from src/features/text_normalizer.py.
 * Used for alignment, orthographic mapping, and evaluation equivalence metrics.
 */

// Paired Traditional -> Simplified character strings (equal length)
const TRAD_CHARS =
  "廣東區縣鎮鄉島灣臺陝寧遼蘇閩贛魯貴雲漢瀋陽陰濱爾齊烏蘭銀薩維壯澳門華豐澤鄭濟廈溫寶雞關興榮錦賀崗嶺峽灘溪溝壩橋莊園場廠館廳院醫學營站碼頭環雙鳳鶴鵬鴻麗樂順達運國際貿業創匯網訊飛機車鐵鋼藍綠紅黃觀嶼衛鹽壢蘆龜鶯苓萬寫領璽實體內結點號樓棟單層閣軒盧廬鋪舖邊裡裏鄰圍電話聯絡繫係貨郵遞發寄收請幫謝煩盡儘給過進這個們備註編確認對簽親買賣退換別錯誤緊急勞吳紀鄧趙錢孫馮陳蔣韓楊許呂張鄒葉蕭鍾羅譚陸賈韋嚴龔麥劉馬林何郭梁宋唐曹彭曾程蔡潘袁於魏薛閻餘杜戴夏汪田任姜範方石姚廖熊金郝孔崔康邱秦江史顧侯邵孟段雷湯尹黎易常武喬賴文龐樊殷施陶洪翟安顏倪亞凱傑偉剛勇軍輝濤靜潔穎曉強鋒銘宇連球融行科技軟件數江開啟經術產農村社屯巷弄條衚衕廟寺塔庭府邸宅舍寓戶座幢側旁面尾頂底外間舊新老兩億庫倉店攤櫃檯校師職藝圖書博物劇影視子氣動力熱泉濕滄濰淄臨沂棗萊蕪濮漯駐荊襄隨嶽婁懷郴衡汕湛茂肇揭欽防來賓瓊儋瀘綿資涼遵義畢節銅黔則鹹漢峪酒隴衛吐番勒錫察呼倫貝彥淖營盤葫鬆鮮鴨綏無揚遷紹衢蚌渦亳宣景鷹饒撫島煙聊頂峽堰岡株界益遠莞亞貢遂盤昆靖鹹桃";
const SIMP_CHARS =
  "广东区县镇乡岛湾台陕宁辽苏闽赣鲁贵云汉沈阳阴滨尔齐乌兰银萨维壮澳门华丰泽郑济厦温宝鸡关兴荣锦贺岗岭峡滩溪沟坝桥庄园场厂馆厅院医学营站码头环双凤鹤鹏鸿丽乐顺达运国际贸业创汇网讯飞机车铁钢蓝绿红黄观屿卫盐坜芦龟莺苓万写领玺实体内结点号楼栋单层阁轩卢庐铺铺边里里邻围电话联络系系货邮递发寄收请帮谢烦尽尽给过进这个们备注编确认对签亲买卖退换别错误紧急劳吴纪邓赵钱孙冯陈蒋韩杨许吕张邹叶萧钟罗谭陆贾韦严龚麦刘马林何郭梁宋唐曹彭曾程蔡潘袁于魏薛阎余杜戴夏汪田任姜范方石姚廖熊金郝孔崔康邱秦江史顾侯邵孟段雷汤尹黎易常武乔赖文庞樊殷施陶洪翟安颜倪亚凯杰伟刚勇军辉涛静洁颖晓强锋铭宇连球融行科技软件数江开启经术产农村社屯巷弄条胡同庙寺塔庭府邸宅舍寓户座幢侧旁面尾顶底外间旧新老两亿库仓店摊柜台校师职艺图书博物剧影视子气动力热泉湿沧潍淄临沂枣莱芜濮漯驻荆襄随岳娄怀郴衡汕湛茂肇揭钦防来宾琼儋泸绵资凉遵义毕节铜黔则咸汉峪酒陇卫吐番勒锡察呼伦贝彦淖营盘葫松鲜鸭绥无扬迁绍衢蚌涡亳宣景鹰饶抚岛烟聊顶峡堰冈株界益远莞亚贡遂盘昆靖咸桃";

const T2S_MAP = new Map<string, string>();
for (let i = 0; i < Math.min(TRAD_CHARS.length, SIMP_CHARS.length); i++) {
  const t = TRAD_CHARS[i];
  const s = SIMP_CHARS[i];
  if (t !== s && !T2S_MAP.has(t)) {
    T2S_MAP.set(t, s);
  }
}

const KEEP_RE =
  /[^\u4e00-\u9fff\u3400-\u4dbf0-9a-zA-Z，,。.；;：:！!？?、（）()【】\[\]《》<>"'“”‘’\-—_/\\|@#%&*+=·…\s]/g;

const EMOJI_RE =
  /[\u{1F300}-\u{1FAFF}\u{1F000}-\u{1F02F}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}\u{2190}-\u{21FF}\u{2B00}-\u{2BFF}\u{FE00}-\u{FE0F}\u{200D}\u{20E3}]+/gu;

export function fullwidthToHalfwidth(text: string): string {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    let code = text.charCodeAt(i);
    if (code === 0x3000) {
      code = 32;
    } else if (code >= 0xff01 && code <= 0xff5e) {
      code -= 0xfee0;
    }
    out += String.fromCharCode(code);
  }
  return out;
}

export function stripEmoji(text: string): string {
  return text.replace(EMOJI_RE, "");
}

export function stripSpecial(text: string): string {
  return text.replace(KEEP_RE, "");
}

export function toSimplified(text: string): string {
  let out = "";
  for (const ch of text) {
    out += T2S_MAP.get(ch) ?? ch;
  }
  return out;
}

/**
 * Character-for-character orthographic normalization preserving string length
 * (for index-aligned raw span recovery on BMP characters).
 */
export function normalizeCharAligned(text: string): string {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    let code = text.charCodeAt(i);
    if (code === 0x3000) {
      out += " ";
      continue;
    }
    if (code >= 0xff01 && code <= 0xff5e) {
      code -= 0xfee0;
    }
    const ch = String.fromCharCode(code);
    out += T2S_MAP.get(ch) ?? ch;
  }
  return out;
}

export function normalize(text: string): string {
  let s = fullwidthToHalfwidth(text);
  s = stripEmoji(s);
  s = stripSpecial(s);
  s = toSimplified(s);
  s = s.replace(/[ \t\r\f\v]+/g, " ");
  return s.trim();
}
