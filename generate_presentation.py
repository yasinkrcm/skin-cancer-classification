"""19 slaytlık proje sunumunu (grafikler + HTML + PDF) gerçek veri ve modellerden üretir.

Kullanım:
  python generate_presentation.py --author "Yasin Karaçam" --student-id "Öğrenci No" --device cpu
"""
import argparse
import html
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import device_for
from presentation_charts import (
    VARIANT_SPECS,
    compute_split_metrics,
    find_model_runs,
    get_predictions,
    make_ensemble_df,
    plot_all_train_curves,
    plot_confidence_calibration,
    plot_confusion_matrices,
    plot_densenet_arch,
    plot_densenet_scaling,
    plot_gradcam_grid,
    plot_per_class_f1_bars,
    plot_roc_pr_pair,
    plot_samples_grid,
    plot_split_distribution,
    plot_test_comparison_bars,
    plot_train_curves,
)

CHROME_CANDIDATES = [
    Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'),
    Path('/Applications/Chromium.app/Contents/MacOS/Chromium'),
    Path('/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'),
]


def fmt_pct(val: float, decimals: int = 2) -> str:
    return f'%{val * 100:.{decimals}f}'.replace('.', ',')


def fmt_num(val: float, decimals: int = 4) -> str:
    return f'{val:.{decimals}f}'


def esc(text) -> str:
    return html.escape(str(text))


def find_chrome() -> Path | None:
    for p in CHROME_CANDIDATES:
        if p.is_file():
            return p
    for name in ('google-chrome', 'chromium', 'chromium-browser'):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def slide_header(section: str, title: str, subtitle: str, page: int, total: int = 20) -> str:
    return f"""
    <div class="accent-strip"></div>
    <div class="header">
      <div class="header-left">
        <div class="header-top">
          <span class="sec-pill">{esc(section)}</span>
          <span class="header-title">{esc(title)}</span>
        </div>
        <div class="header-sub">{esc(subtitle)}</div>
      </div>
      <div class="page-pill">{page:02d} / {total}</div>
    </div>
    """


def card_bullets(heading: str, items: list[tuple[str, str]], cream: bool = False) -> str:
    cls = 'card cream' if cream else 'card'
    lis = ''.join(f'<li><strong>{esc(k)}:</strong> {esc(v)}</li>' for k, v in items)
    return f"""
    <div class="{cls}">
      <h3>{esc(heading)}</h3>
      <ul>{lis}</ul>
    </div>
    """


def build_roc_bullets(model_label: str, val_res: dict | None, test_res: dict | None, classes, pending_msg: str) -> str:
    if val_res is None or test_res is None:
        return f"""
        <div class="card">
          <ul class="compact-list">
            <li><strong>Durum ({esc(model_label)}):</strong> {esc(pending_msg)}</li>
            <li><strong>Otomatik Güncelleme:</strong> Eğitim tamamlandığında <code>python generate_presentation.py</code> çalıştırılarak Validasyon (332 görüntü / 118 hasta) ve Test (333 görüntü / 192 hasta) ROC-PR eğrileri otomatik olarak bu slayda eklenecektir.</li>
          </ul>
        </div>
        """
    val_cls = ', '.join(f'{c}: {val_res["per_class"][c]["roc_auc"]:.4f}' for c in classes)
    test_cls = ', '.join(f'{c}: {test_res["per_class"][c]["roc_auc"]:.4f}' for c in classes)
    return f"""
    <div class="card">
      <ul class="compact-list">
        <li><strong>Validasyon ({val_res["n_images"]} Görüntü / {val_res["n_patients"]} Hasta):</strong> Macro ROC-AUC = {val_res["macro_roc_auc"]:.4f} | Macro AP = {val_res["macro_ap"]:.4f} ({esc(val_cls)}).</li>
        <li><strong>Test ({test_res["n_images"]} Görüntü / {test_res["n_patients"]} Hasta):</strong> Macro ROC-AUC = {test_res["macro_roc_auc"]:.4f} | Macro AP = {test_res["macro_ap"]:.4f} ({esc(test_cls)}).</li>
      </ul>
    </div>
    """


def render_html(ctx: dict) -> str:
    figs = ctx['figs']
    ev = ctx['eval_results']
    ens = ctx['ensemble']
    classes = ctx['classes']
    split_rows = ctx['split_rows']
    raw_info = ctx['raw_info']

    finished_specs = [s for s in VARIANT_SPECS if ev.get(s['key']) and ev[s['key']]['finished']]
    best_single = max(finished_specs, key=lambda s: ev[s['key']]['test']['accuracy']) if finished_specs else None

    # Slide 13 table rows
    comp_rows_html = []
    bar_rows = []
    for spec in VARIANT_SPECS:
        k = spec['key']
        r = ev.get(k)
        is_best = best_single and best_single['key'] == k and ens is None
        row_cls = ' class="highlight"' if is_best else ''
        if r and r['finished']:
            t = r['test']
            comp_rows_html.append(
                f'<tr{row_cls}><td><strong>{esc(spec["label"])}</strong></td><td>{esc(spec["scale"])}</td>'
                f'<td>224×224</td><td>{spec["params_m"]:.2f} M</td>'
                f'<td>{fmt_pct(t["accuracy"])}</td><td>{fmt_pct(t["macro_precision"])}</td>'
                f'<td>{fmt_pct(t["macro_recall"])}</td><td>{fmt_pct(t["macro_f1"])}</td>'
                f'<td>{fmt_pct(t["macro_roc_auc"])}</td><td>{fmt_pct(t["patient_accuracy"])}</td></tr>'
            )
            bar_rows.append({
                'x_label': f'{spec["label"]}\n(224×224)',
                **{m: t[m] for m in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_roc_auc', 'patient_accuracy')},
            })
        else:
            status_txt = f'Epoch {r["epochs_run"]}' if r else 'Bekleniyor'
            comp_rows_html.append(
                f'<tr class="pending"><td><strong>{esc(spec["label"])}</strong></td><td>{esc(spec["scale"])}</td>'
                f'<td>224×224</td><td>{spec["params_m"]:.2f} M</td>'
                f'<td colspan="6">Eğitim devam ediyor / bekleniyor ({esc(status_txt)})</td></tr>'
            )

    if ens is not None:
        t = ens['test']
        total_p = sum(s['params_m'] for s in finished_specs)
        ens_name = f"{len(finished_specs)}'lü Ensemble ({'+'.join(s['label'].split('-')[1] for s in finished_specs)})"
        comp_rows_html.append(
            f'<tr class="highlight"><td><strong>{esc(ens_name)}</strong></td><td>Ortak Karar</td>'
            f'<td>224×224</td><td>{total_p:.2f} M</td>'
            f'<td><strong>{fmt_pct(t["accuracy"])}</strong></td><td><strong>{fmt_pct(t["macro_precision"])}</strong></td>'
            f'<td><strong>{fmt_pct(t["macro_recall"])}</strong></td><td><strong>{fmt_pct(t["macro_f1"])}</strong></td>'
            f'<td><strong>{fmt_pct(t["macro_roc_auc"])}</strong></td><td><strong>{fmt_pct(t["patient_accuracy"])}</strong></td></tr>'
        )
        bar_rows.append({
            'x_label': f'{len(finished_specs)}\'lü Ensemble\n(Ortak Karar)',
            **{m: t[m] for m in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_roc_auc', 'patient_accuracy')},
        })

    # Re-generate Slide 13 bar chart with exact bar_rows
    if bar_rows:
        plot_test_comparison_bars(bar_rows, figs['test_bars'])
    else:
        plot_roc_pr_pair('Test Karşılaştırma', None, None, classes, figs['test_bars'], pending_note='Tamamlanan model bekleniyor.')

    # Variant table for Slide 9
    var_rows_html = []
    for spec in VARIANT_SPECS:
        k = spec['key']
        r = ev.get(k)
        s = r['settings'] if r else {}
        bs = s.get('batch_size', 32)
        acc_s = s.get('accum_steps', 1) or 1
        eff = bs * acc_s
        lr_val = f'{s["lr"]:.0e}' if s.get('lr') else '3e-4 / 1e-4'
        mix_txt = 'Açık (Mixup α=0,2 · uygulama olasılığı p=0,5 · CutMix α=1,0)' if (s.get('mixup_prob') or 0) > 0 else ('Kapalı' if r else 'Açık (Mixup α=0,2 · p=0,5 · CutMix α=1,0)')
        hl = ' class="highlight"' if spec['key'] == 'densenet121' else ''
        var_rows_html.append(
            f'<tr{hl}><td><strong>{esc(spec["label"])}</strong></td><td>{esc(spec["scale"])}</td>'
            f'<td>{esc(spec["blocks"])}</td><td>224 × 224</td><td>{esc(spec["last_ch"])}</td>'
            f'<td>{spec["params_m"]:.2f} M</td><td>{bs} × {acc_s} (={eff})</td><td>{esc(lr_val)} | {esc(mix_txt)}</td></tr>'
        )

    # Dynamic findings summary for Slides 12, 13, 14, 15, 17
    dn121 = ev.get('densenet121')
    dn169 = ev.get('densenet169')
    dn201 = ev.get('densenet201')

    dn121_test = dn121['test'] if (dn121 and dn121['finished']) else None
    dn121_val = dn121['val'] if (dn121 and dn121['finished']) else None

    # Featured curve info on Slide 12
    featured_curve = dn201 if (dn201 and dn201['finished']) else (dn121 if (dn121 and dn121['finished']) else None)
    if dn201 and dn201['finished']:
        t201 = dn201['test']
        v201 = dn201['val']
        s12_notes = [
            ('ROC-PR', f'Val Macro AUC {v201["macro_roc_auc"]:.4f}; Test Macro AUC {t201["macro_roc_auc"]:.4f} (en yüksek {max(t201["per_class"].items(), key=lambda x: x[1]["roc_auc"])[0]}: {max(v["roc_auc"] for v in t201["per_class"].values()):.4f}).'),
            ('Eğitim Seyri', f'En iyi doğrulama Macro-F1 ({v201["macro_f1"]:.4f}) {dn201["best_epoch"]}. epochta elde edilmiştir.'),
            ('Early Stopping', f'Toplam {dn201["epochs_run"]} epoch ({dn201["train_seconds"]/60:.1f} dk) çalıştıktan sonra erken durdurma uygulanmıştır.'),
            ('Eğri Üzerindeki Sıçrama (Epoch 15→17)', 'Train Accuracy 0,91 → 0,74 düşmesi koşunun sistem çökmesi sonrası 8. epoch checkpointinden devam ettirilmesinden kaynaklanır: resume sırasında AdamW optimizer momentları sıfırlanmış, yüksek başlangıç LR ile geçici salınım oluşmuştur. Cosine LR düştükçe eğitim yatışmış; en iyi ağırlık (10. epoch) salınımdan ÖNCE kaydedildiği için model genelleme etkilenmemiştir.'),
        ]
    elif dn121 and dn121['finished']:
        t121 = dn121['test']
        v121 = dn121['val']
        s12_notes = [
            ('DenseNet-201 Durumu', 'DenseNet-201 eğitimi henüz tamamlanmadı; alt sol grafikte tamamlanan DenseNet-121 eğrileri referans olarak gösterilmektedir.'),
            ('DenseNet-121 Seyri', f'Güncel pipeline eğitiminde ({len(dn121["history"])} epoch, {dn121["train_seconds"]/60:.1f} dk) en iyi doğrulama Macro-F1 ({v121["macro_f1"]:.4f}) {dn121["best_epoch"]}. epochta seçilmiştir.'),
            ('Aşırı Öğrenme Kontrolü', '44–74. epoch arasında Train Accuracy 0,81 → 0,89 yükselirken Val Accuracy 0,72–0,74 bandında kalmış; best.pt ile genelleme korunmuştur.'),
        ]
    else:
        s12_notes = [('Durum', 'Eğitim eğrileri modeller tamamlandıkça eklenecektir.')]

    # Confusion matrix insights (Slide 14)
    cm_notes = []
    if finished_specs:
        summary_parts = []
        for sp in finished_specs:
            cm = ev[sp['key']]['test']['cm_image']
            i_ack, i_bcc, i_nev, i_scc, i_sek = range(5)
            ack_bcc = int(cm[i_ack, i_bcc] + cm[i_bcc, i_ack])
            scc_bcc = int(cm[i_scc, i_bcc] + cm[i_bcc, i_scc])
            malign_total = int(cm[i_bcc].sum() + cm[i_scc].sum())
            malign_to_benign = int(cm[i_bcc, i_nev] + cm[i_bcc, i_sek] + cm[i_scc, i_nev] + cm[i_scc, i_sek])
            summary_parts.append((sp['label'], ack_bcc, scc_bcc, malign_to_benign, malign_total))

        cm_notes.append((
            'En Çok Karışan Çiftler (ACK ↔ BCC & SCC ↔ BCC)',
            '; '.join(f'{lbl}: ACK↔BCC {ab}, SCC↔BCC {sb} görüntü' for lbl, ab, sb, _, _ in summary_parts) + '.'
        ))
        cm_notes.append((
            'Kötü / İyi Huylu Ayrımı',
            '; '.join(f'{lbl}: {mb}/{mt} (%{100*mb/mt:.1f})' for lbl, _, _, mb, mt in summary_parts) +
            ' — kötü huylu (BCC+SCC) lezyonların iyi huylu (NEV/SEK) sanılma oranı çok düşüktür.'
        ))
        cm_notes.append((
            'Neden SCC En Zor Sınıf?',
            'Veri setinde yalnızca 184 SCC görüntüsü vardır (testte 28) ve klinik görünümü BCC/ACK ile büyük ölçüde örtüşür.'
        ))
    else:
        cm_notes.append(('Durum', 'Karmaşıklık matrisleri modeller tamamlandıkça hesaplanacaktır.'))

    # Summary range for Slide 17
    if finished_specs:
        accs = [ev[s['key']]['test']['accuracy'] for s in finished_specs]
        aucs = [ev[s['key']]['test']['macro_roc_auc'] for s in finished_specs]
        acc_str = fmt_pct(accs[0]) if len(accs) == 1 else f'{fmt_pct(min(accs))} → {fmt_pct(max(accs))}'
        auc_str = f'{aucs[0]:.4f}' if len(aucs) == 1 else f'{min(aucs):.4f} → {max(aucs):.4f}'
        if ens:
            s17_genel = (
                f"Tekil modeller {fmt_pct(min(accs))}–{fmt_pct(max(accs))} doğruluk aralığında kaldı. "
                f"3'lü ensemble {fmt_pct(ens['test']['accuracy'])} doğruluk, "
                f"{ens['test']['macro_roc_auc']:.4f} AUC ve {fmt_pct(ens['test']['patient_accuracy'])} hasta doğruluğuna ulaştı."
            )
        else:
            s17_genel = f'Hasta bazlı sızıntısız MILP bölmede tamamlanan DenseNet model(ler)iyle test doğruluğu {acc_str} ve Macro ROC-AUC {auc_str} elde edilmiştir.'
    else:
        s17_genel = 'Hasta bazlı sızıntısız MILP bölme ve DenseNet mimarileriyle eğitim süreci yürütülmektedir.'

    # Slide 15 note
    if best_single:
        bt = ev[best_single['key']]['test']
        s15_perf = f'Tamamlanan modeller arasında en yüksek görüntü doğruluğu {best_single["label"]} ile {fmt_pct(bt["accuracy"])} (Hasta: {fmt_pct(bt["patient_accuracy"])}, Macro F1: {fmt_pct(bt["macro_f1"])}) olarak ölçülmüştür.'
    else:
        s15_perf = 'Tekil modeller tamamlandığında karşılaştırmalı test skorları burada özetlenecektir.'

    # Confidence calibration (from report.md methodology)
    conf_html = ''
    if best_single:
        bdf = ev[best_single['key']]['test_df']
        ok_mask = bdf['true_label'] == bdf['predicted_label']
        c_ok = float(bdf.loc[ok_mask, 'confidence'].mean())
        c_err = float(bdf.loc[~ok_mask, 'confidence'].mean()) if (~ok_mask).any() else 0.0
        bins = [
            ('< 0.5', bdf['confidence'] < 0.5),
            ('0.5–0.7', (bdf['confidence'] >= 0.5) & (bdf['confidence'] < 0.7)),
            ('0.7–0.9', (bdf['confidence'] >= 0.7) & (bdf['confidence'] < 0.9)),
            ('≥ 0.9', bdf['confidence'] >= 0.9),
        ]
        b_rows = ''.join(
            f'<tr><td>{lbl}</td><td>{int(m.sum())}</td><td>{fmt_pct(float(ok_mask[m].mean())) if m.any() else "-"}</td></tr>'
            for lbl, m in bins
        )
        conf_html = f"""
        <div class="mini-conf">
          <div class="mini-title">Güven Skoru Kalibrasyonu ({esc(best_single["label"])})</div>
          <div class="mini-sub">Doğru ort: {c_ok:.2f} | Hatalı ort: {c_err:.2f}</div>
          <table class="mini-table">
            <thead><tr><th>Güven</th><th>N</th><th>Doğruluk</th></tr></thead>
            <tbody>{b_rows}</tbody>
          </table>
        </div>
        """

    # Analysis charts from output/analysis/
    an_dir = ctx['analysis_dir']
    img_stats_uri = (an_dir / 'image_stats.png').resolve().as_uri() if (an_dir / 'image_stats.png').is_file() else ''
    sex_uri = (an_dir / 'sex_by_class.png').resolve().as_uri() if (an_dir / 'sex_by_class.png').is_file() else ''
    cls_dist_uri = (an_dir / 'class_distribution.png').resolve().as_uri() if (an_dir / 'class_distribution.png').is_file() else ''

    # Split table rows HTML
    split_tr = ''
    for row in split_rows:
        hl = ' class="total-row"' if row['cls'] == 'TOPLAM' else ''
        split_tr += (
            f'<tr{hl}><td><strong>{esc(row["cls"])}</strong></td>'
            f'<td>{row["tr_img"]}</td><td>{row["tr_pat"]}</td>'
            f'<td>{row["va_img"]}</td><td>{row["va_pat"]}</td>'
            f'<td>{row["te_img"]}</td><td>{row["te_pat"]}</td>'
            f'<td>{row["tot_img"]}</td><td>{row["tot_pat"]}</td></tr>'
        )

    slides_html = []

    # 1. Cover Slide
    slides_html.append(f"""
    <div class="slide cover-slide">
      <div class="cover-glow"></div>
      <div class="cover-body">
        <div class="cover-pill">DERİN ÖĞRENME PROJESİ • PAD-UFES-20</div>
        <div class="cover-title">CİLT LEZYONLARININ<br><span>DENSENET VARYANTLARI</span> İLE SINIFLANDIRILMASI</div>
        <div class="cover-sub">5 Cilt Lezyonu Sınıfının (ACK / BCC / NEV / SCC / SEK) Klinik Analizi, DenseNet-121 / 169 / 201 &amp; Ensemble Kıyaslaması, Grad-CAM Görselleştirme, Masaüstü GUI ve iOS Prototipi</div>
        <div class="kpi-row">
          <div class="kpi-card"><div class="kpi-val">2.217</div><div class="kpi-lbl">Temiz Klinik Görüntü</div></div>
          <div class="kpi-card"><div class="kpi-val">1.346</div><div class="kpi-lbl">Benzersiz Hasta Grubu</div></div>
          <div class="kpi-card"><div class="kpi-val">3 + 1</div><div class="kpi-lbl">DenseNet &amp; Ensemble</div></div>
          <div class="kpi-card"><div class="kpi-val">%0</div><div class="kpi-lbl">Hasta Sızıntısı (MILP)</div></div>
        </div>
      </div>
      <div class="cover-footer">
        <span>{esc(ctx["author"])} &nbsp;•&nbsp; {esc(ctx["student_id"])} &nbsp;•&nbsp; {esc(ctx["course"])}</span>
        <span>01 / 20</span>
      </div>
    </div>
    """)

    # 2. Slide 2
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 1', 'Hastalık Tanıtımı: Cilt Lezyonları ve Klinik Sınıflar', 'Cilt kanseri ve prekanseröz lezyonların tanımı, klinik bulguları ve ACK / BCC / NEV / SCC / SEK ayrımı', 2)}
      <div class="content grid-2">
        {card_bullets('Cilt Lezyonu Sınıflandırması Nedir?', [
            ('Tanım', 'Ultraviyole (UV) maruziyeti, yaşlanma ve genetik faktörlerle deride gelişen iyi huylu, kanser öncesi (premalign) ve kötü huylu (malign) lezyonların erken ayırt edilmesidir.'),
            ('Belirtiler', 'Asimetri, sınır düzensizliği, renk heterojenliği, çap büyümesi, kanama, kabuklanma ve iyileşmeyen yaralar başlıca klinik uyarılardır.'),
            ('Klinik Tanı', 'Klinik/dermatoskopik muayenenin ardından şüpheli olgularda altın standart olarak histopatolojik biyopsi ile kesin tanı konur.'),
            ('Yapay Zekânın Rolü', 'Birinci basamak ön-taramada yüksek riskli lezyonları önceliklendirir ve Grad-CAM tabanlı görsel karar desteği sunar.'),
        ])}
        {card_bullets('İncelenen 5 Sınıf ve Klinik Risk Ayrımı', [
            ('ACK (Aktinik Keratoz — Kanser Öncesi)', 'Güneş hasarına bağlı yüzeyde kalan prekanseröz lezyon; tedavi edilmezse SCC\'ye dönüşebilir (723 görüntü).'),
            ('BCC (Bazal Hücreli Karsinom — Kötü Huylu)', 'En sık görülen cilt kanseri; yavaş büyür, lokal yıkım yapar ve nadiren metastaz oluşturur (833 görüntü).'),
            ('SCC (Skuamöz Hücreli Karsinom — Kötü Huylu)', 'İkinci en sık cilt kanseri; BCC\'den daha agresif seyreder ve metastaz riski taşır (184 görüntü).'),
            ('NEV & SEK (İyi Huylu Lezyonlar)', 'Melanositik nevüs (sıradan ben, 243) ve seboreik keratoz (234); acil müdahale gerektirmez, takip edilir.'),
        ])}
      </div>
    </div>
    """)

    # 3. Slide 3
    s3_left_img = f'<div class="sub-fig"><img src="{img_stats_uri}" alt="Görüntü İstatistikleri" /></div>' if img_stats_uri else ''
    s3_right_img = f'<div class="sub-fig"><img src="{sex_uri}" alt="Cinsiyet / Eksik Metadata" /></div>' if sex_uri else ''
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 1', 'Klinik Görüntüleme, Metadata Yapısı ve Güvenlik Durumu', 'Akıllı telefon klinik fotoğrafçılığı, biyopsi doğrulama oranı ve veri sızıntısı kısıtları', 3)}
      <div class="content grid-2">
        <div class="card">
          <h3>Görüntüleme ve Klinik Veri Toplama</h3>
          <ul class="compact-list">
            <li><strong>Cihaz / Protokol:</strong> UFES Dermatoloji Kliniğinde (Brezilya) farklı akıllı telefon kameralarıyla çekilmiş klinik lezyon fotoğraflarıdır.</li>
            <li><strong>Çözünürlük Çeşitliliği:</strong> Ham veride 150–3100 piksel aralığında 504 farklı boyut bulunur; eğitimde en-boy oranı korunarak 224×224 Letterbox uygulanır.</li>
            <li><strong>Biyopsi Altın Standardı:</strong> Ham {raw_info["total_raw"]:,} görüntünün {raw_info["biopsed_true"]:,} tanesi (%{100*raw_info["biopsed_true"]/raw_info["total_raw"]:.1f}) histopatolojik biyopsi ile doğrulanmıştır.</li>
          </ul>
          {s3_left_img}
        </div>
        <div class="card">
          <h3>Veri Güvenilirliği ve Etiket Sızıntısı Kısıtları</h3>
          <ul class="compact-list">
            <li><strong>Eksik Metadata Riski:</strong> Cinsiyet, sigara ve cilt kanseri öyküsü sütunları {raw_info["gender_missing"]} satırda (%35) eksiktir; eksiklik sınıflara göre dengesiz dağıldığından metadata modele verilmemiştir.</li>
            <li><strong>Görsel Artefaktlar:</strong> Bazı ACK, BCC ve SCC fotoğraflarında lezyon çevresinde mavi/mor cerrahi kalem işaretleri vardır; sahte ipucu riski Grad-CAM ile denetlenir.</li>
            <li><strong>Klinik Kısıt:</strong> Veri ağırlıklı açık ten tiplerini (Fitzpatrick 1–3) içerir ve ham verideki 52 melanom (MEL) örneği yetersiz sayı nedeniyle çıkarılmıştır.</li>
          </ul>
          {s3_right_img}
        </div>
      </div>
    </div>
    """)

    # 4. Slide 4
    s4_dist_img = (
        f'<div class="sub-fig">'
        f'<div style="font-size:9pt;color:#475569;margin-bottom:5px;"><strong>Şekil: HAM (temizlik öncesi) sınıf dağılımı</strong> — temizlenmiş sayılar Slayt 2 ve Slayt 6 tablolarındadır (ör. BCC 845 → 833).</div>'
        f'<img src="{cls_dist_uri}" alt="Ham Sınıf Dağılımı" /></div>'
    ) if cls_dist_uri else ''
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 2', 'Veri Seti Tanıtımı: PAD-UFES-20 Künyesi ve Örnek Görüntüler', 'skin-cancer (PAD-UFES-20 / Kaggle mahdavi1202) temizlik adımları ve 5 sınıftan örnekler', 4)}
      <div class="content split-38-62">
        <div class="card">
          <h3>Veri Seti Künyesi</h3>
          <ul class="compact-list">
            <li><strong>Kaynak:</strong> Pacheco et al. (PAD-UFES-20, Data in Brief 2020) — Kaggle mahdavi1202/skin-cancer.</li>
            <li><strong>Ham Veri:</strong> {raw_info["n_patients"]:,} hastaya ({raw_info["n_lesions"]:,} lezyon) ait {raw_info["total_raw"]:,} adet etiketli klinik cilt görüntüsü.</li>
            <li><strong>MEL Dışlama (2.298 → 2.246):</strong> Melanom (MEL) sınıfı yalnızca 52 görüntü (%2,3) içerdiğinden val/test (%15) payında güvenilir ölçüm yapılamadığı için çıkarılmıştır.</li>
            <li><strong>Piksel Temizliği (2.246 → 2.217):</strong> split.py SHA-256 kontrolüyle 3 kopya ve 26 çelişkili görüntü çıkarılarak 2.217 temiz görüntü (1.346 hasta) elde edilmiştir.</li>
          </ul>
          {s4_dist_img}
        </div>
        <div class="fig-box">
          <img src="{figs['samples'].resolve().as_uri()}" alt="Örnek Görüntüler" />
        </div>
      </div>
    </div>
    """)

    # 5. Slide 5
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 2', 'Hasta Bazlı (Patient-Level) Bölme ve Görüntü Ön İşleme', 'MILP grup optimizasyonu ile sıfır sızıntı ve AlbumentationsX + Mixup/CutMix adımları', 5)}
      <div class="content grid-2">
        {card_bullets('Hasta Bazlı Bölme (Sıfır Sızıntı)', [
            ('Hasta Kimliği (patient_id)', 'Aynı hastanın tüm lezyon ve çekimleri tek grupta tutulur; kopya piksel eşleşmeleri Union-Find ile birleştirilir.'),
            ('MILP Grup Optimizasyonu', 'split.py içinde scipy.optimize.milp ile %70 / %15 / %15 hedeflerine en yakın bölme hesaplanır (rastgele bölmede %59,7 hasta sızıntısı oluşurdu).'),
            ('Doğrulama (0 Kesişim)', 'analyze_data.py --dataset Dataset raporuyla 1.346 hasta grubunun 0 tanesinin birden çok bölümde yer aldığı doğrulanmıştır.'),
        ])}
        {card_bullets('Ön İşleme ve Veri Artırma', [
            ('Boyutlandırma (Letterbox)', 'Görüntüler en-boy oranı korunarak siyah kenarlıkla 224×224 piksele tamamlanır ve ImageNet ortalaması/std ile normalize edilir.'),
            ('Augmentation (Yalnızca Train)', 'AlbumentationsX ile yatay/dikey çevirme, 90° döndürme, Affine (±45°), ColorJitter, Blur/Noise ve CoarseDropout uygulanır; Val/Test\'te kapalıdır.'),
            ('Sınıf Dengesizliği & Düzenlileştirme', '4,5× dengesizlik için sqrt sınıf ağırlıklı CrossEntropy, Mixup (0,2) / CutMix (1,0) ve Label Smoothing (0,1) desteklenir.'),
        ])}
      </div>
    </div>
    """)

    # 6. Slide 6
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 2', 'Train / Validation / Test Sınıf Dağılım Tablosu (%70 / %15 / %15)', 'Eğitim, doğrulama ve test kümelerindeki görüntü ve benzersiz hasta sayıları', 6)}
      <div class="content col-stack">
        <table class="data-table">
          <thead>
            <tr>
              <th>Lezyon Sınıfı</th><th>Train Görüntü</th><th>Train Hasta</th>
              <th>Val Görüntü</th><th>Val Hasta</th>
              <th>Test Görüntü</th><th>Test Hasta</th>
              <th>Toplam Görüntü</th><th>Toplam Hasta</th>
            </tr>
          </thead>
          <tbody>{split_tr}</tbody>
        </table>
        <div class="fig-box flex-1">
          <img src="{figs['split_dist'].resolve().as_uri()}" alt="Sınıf Dağılım Grafiği" />
        </div>
      </div>
    </div>
    """)

    # 7. Slide 7
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 3', 'Model Tanıtımı: DenseNet (2017) Tarihçesi ve Yoğun Bağlantı', 'Gao Huang, Zhuang Liu, Laurens van der Maaten & Kilian Q. Weinberger (CVPR 2017)', 7)}
      <div class="content split-38-62">
        {card_bullets('DenseNet Tarihçesi, Problemi ve Çözümü', [
            ('Tarihçe ve Yazarlar', '2017 yılında Cornell, Tsinghua ve Facebook AI Research ekibi tarafından geliştirilmiş ve CVPR 2017 En İyi Makale ödülünü almıştır.'),
            ('Problem', 'Derin CNN\'lerde katman sayısı arttıkça gradyanlar geriye doğru zayıflar (vanishing gradient) ve erken katmanlardaki düşük seviye doku bilgisi kaybolur.'),
            ('Çözüm (Dense Connectivity)', 'Her katman önceki tüm katmanların çıktılarını kanal birleştirme (concatenation) ile doğrudan girdi olarak alır.'),
            ('Dermatoloji Etkisi', 'Kenar, pigment ağı ve renk geçişi gibi erken görsel ipuçları kaybolmadan son sınıflandırıcıya taşınır; parametre verimliliği artar.'),
        ])}
        <div class="fig-box">
          <img src="{figs['densenet_scaling'].resolve().as_uri()}" alt="DenseNet Ölçekleme" />
        </div>
      </div>
    </div>
    """)

    # 8. Slide 8
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 3', 'DenseNet Mimari Özellikleri: Dense Block ve Transition Katmanı', 'Yoğun darboğaz blokları (k=32), özellik yeniden kullanımı ve boyut azaltma yapısı', 8)}
      <div class="content col-stack">
        <div class="fig-box h-52">
          <img src="{figs['densenet_arch'].resolve().as_uri()}" alt="DenseNet Mimarisi" />
        </div>
        {card_bullets('Temel Mimari Bileşenler (timm — ImageNet Ön Eğitimi)', [
            ('Dense Block & Growth Rate (k=32)', 'Her darboğaz katmanı önceki tüm özellik haritalarına 32 yeni kanal ekler; toplam bilgi akışı katmanlar boyunca korunur.'),
            ('Bottleneck Tasarımı (1×1 + 3×3 Conv)', '3×3 evrişim öncesinde 1×1 daraltma (4k=128 kanal) uygulayarak hesaplama maliyetini ve bellek tüketimini düşürür.'),
            ('Transition Katmanı (θ=0,5)', 'Dense bloklar arasında 1×1 Conv ile kanal sayısını yarıya indirir ve 2×2 Average Pooling ile uzamsal boyutu küçültür.'),
            ('Ön Eğitim & Başlık (timm)', 'ImageNet ön eğitimli ağırlıklar, Stochastic Depth (drop_path=0,2), Dropout (0,3–0,4) ve diferansiyel öğrenme oranı kullanılmıştır.'),
        ])}
      </div>
    </div>
    """)

    # 9. Slide 9
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 3', 'Kullanılan 3 Varyantın (121, 169, 201) Teknik Farkları ve Eğitim Düzeni', 'densenet121 / densenet169 / densenet201 mimari ölçekleri, hiperparametreler ve deney kısıtları', 9)}
      <div class="content col-stack">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model Adı</th><th>Varyant Ölçeği</th><th>Blok Yapısı (L1–L4)</th>
              <th>Çözünürlük</th><th>Son Kanal</th><th>Parametre</th>
              <th>Batch×Accum</th><th>LR | Mixup/CutMix</th>
            </tr>
          </thead>
          <tbody>{"".join(var_rows_html)}</tbody>
        </table>
        {card_bullets('Eğitim Stratejisi ve Metodolojik Notlar', [
            ('Erken Durdurma & Seçim', 'En iyi ağırlık (best.pt) doğrulama Macro-F1 skoruna göre seçilir; patience = 15 üç varyantta da aynıdır. Best epoch → durma epoch ilişkisi: DenseNet-121 → 39 + 15 = 54, DenseNet-169 → 36 + 15 = 51, DenseNet-201 → 10 + 15 = 25.'),
            ('Optimizasyon', 'AdamW, CosineAnnealingLR (Linear Warmup), sqrt sınıf ağırlıklı kayıp fonksiyonu ve Apple Silicon (MPS) üzerinde eğitim yürütülmüştür.'),
            ('Ortak Eğitim Rejimi ve Gerçek Fark', 'Üç varyant da aynı çekirdek pipeline ile eğitilmiştir: Mixup α=0,2 (uygulama olasılığı p=0,5), CutMix α=1,0, Label Smoothing 0,1, başlangıç LR 3e-4 ve patience 15. Tek koşul farkı hedef epoch sayısıdır: DenseNet-121 80, 169 ve 201 ise 100 epoch hedefiyle eğitilmiştir.'),
            ('Tek Çalıştırma (Single Run)', 'Her model seed=42 sabit rastgele tohumuyla bir kez eğitilmiştir; çoklu tohum güven aralığı hesaplanmamıştır.'),
        ])}
      </div>
    </div>
    """)

    # 10. Slide 10 (DenseNet-121)
    p10 = f'Ağırlıklar: {dn121["run_info"]["run_dir"].relative_to(ctx["root"])}/best.pt | Sol: Validasyon • Sağ: Test' if dn121 else 'Bekleniyor | Sol: Validasyon • Sağ: Test'
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 4', 'Sınıf Bazlı ROC-AUC ve Precision-Recall — Küçük Varyant (DenseNet-121 • 224×224)', p10, 10)}
      <div class="content col-stack">
        <div class="fig-box flex-1">
          <img src="{figs['roc_121'].resolve().as_uri()}" alt="DenseNet-121 ROC-PR" />
        </div>
        {build_roc_bullets('DenseNet-121', dn121['val'] if dn121 and dn121['finished'] else None, dn121['test'] if dn121 and dn121['finished'] else None, classes, 'DenseNet-121 eğitimi henüz tamamlanmadı.')}
      </div>
    </div>
    """)

    # 11. Slide 11 (DenseNet-169)
    if dn169 and dn169['finished']:
        p11 = f'Ağırlıklar: {dn169["run_info"]["run_dir"].relative_to(ctx["root"])}/best.pt | Sol: Validasyon • Sağ: Test'
        pending169 = ''
    else:
        ep169 = f'Şu an Epoch {dn169["epochs_run"]}' if dn169 else 'Başlamadı'
        p11 = f'Durum: Eğitim devam ediyor ({ep169}) | Sol: Validasyon Kümesi • Sağ: Test Kümesi'
        pending169 = f'DenseNet-169 eğitimi şu anda devam ediyor ({ep169} tamamlandı).'
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 4', 'Sınıf Bazlı ROC-AUC ve Precision-Recall — Orta Varyant (DenseNet-169 • 224×224)', p11, 11)}
      <div class="content col-stack">
        <div class="fig-box flex-1">
          <img src="{figs['roc_169'].resolve().as_uri()}" alt="DenseNet-169 ROC-PR" />
        </div>
        {build_roc_bullets('DenseNet-169', dn169['val'] if dn169 and dn169['finished'] else None, dn169['test'] if dn169 and dn169['finished'] else None, classes, pending169)}
      </div>
    </div>
    """)

    # 12. Slide 12 (DenseNet-201 + Curves)
    if dn201 and dn201['finished']:
        p12 = f'Üst: DenseNet-201 ROC-PR (Test Macro AUC: {fmt_pct(dn201["test"]["macro_roc_auc"])}) | Alt Sol: Train / Val Eğrileri'
        curve_title = 'DenseNet-201 Eğrilerinin Değerlendirmesi'
    else:
        p12 = 'Üst: DenseNet-201 ROC-PR (Bekleniyor) | Alt Sol: Referans Train / Validation Eğrileri'
        curve_title = 'Eğitim Eğrilerinin Değerlendirmesi'
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 4', 'Büyük Varyant (DenseNet-201 • 224×224) — ROC-PR ve Train / Validation Eğrileri', p12, 12)}
      <div class="content col-stack">
        <div class="fig-box h-46">
          <img src="{figs['roc_201'].resolve().as_uri()}" alt="DenseNet-201 ROC-PR" />
        </div>
        <div class="grid-2 flex-1">
          <div class="fig-box">
            <img src="{figs['train_curves'].resolve().as_uri()}" alt="Train / Val Eğrileri" />
          </div>
          {card_bullets(curve_title, s12_notes, cream=True)}
        </div>
      </div>
    </div>
    """)

    # 13. Slide 13 (Tüm modellerin eğrileri — kombine tam genişlik figür)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 4', 'Tüm Modellerin Eğitim Eğrileri (Loss, Accuracy & Macro-F1)', 'DenseNet-121 (yeni), DenseNet-169 ve DenseNet-201 için epoch bazlı eğitim/doğrulama eğrileri — her model tam genişlikte bir satır; noktalı dikey çizgi best epoch', 13)}
      <div class="content col-stack">
        <div class="fig-box flex-1">
          <img src="{figs['curves_all'].resolve().as_uri()}" alt="Tüm modellerin eğitim eğrileri" />
        </div>
      </div>
    </div>
    """)

    # 14. Slide 14 (Test Comparison)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Test Sonuçları: Varyant ve Ensemble Performans Kıyaslaması', 'Test kümesi (333 cilt lezyonu görüntüsü / 192 hasta grubu) metrikleri ve sınıf bazlı F1 analizi', 14)}
      <div class="content col-stack">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model</th><th>Ölçek</th><th>Çözünürlük</th><th>Parametre</th>
              <th>Görüntü Acc</th><th>Precision</th><th>Recall</th>
              <th>Macro F1</th><th>ROC-AUC</th><th>Hasta Acc</th>
            </tr>
          </thead>
          <tbody>{"".join(comp_rows_html)}</tbody>
        </table>
        <div style="font-size:9.5pt;color:#475569;margin:2px 0 4px 4px;">
          <strong>Tanım — Hasta Acc:</strong> hastaya ait tüm görüntülerin sınıf olasılıkları hasta düzeyinde ortalanır ve bu ortalama olasılıkla sınıflandırma yapılır; doğruluk hasta başına hesaplanır (333 görüntü → 192 hasta kararı).
        </div>
        <div class="grid-2 flex-1">
          <div class="fig-box">
            <img src="{figs['test_bars'].resolve().as_uri()}" alt="Test Kıyaslama Çubukları" />
          </div>
          <div class="fig-box">
            <img src="{figs['per_class_f1'].resolve().as_uri()}" alt="Sınıf Bazlı F1" />
          </div>
        </div>
      </div>
    </div>
    """)

    # 14. Slide 14 (Confusion Matrices)
    s14_lis = ''.join(f'<li><strong>{esc(k)}:</strong> {esc(v)}</li>' for k, v in cm_notes)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Test Verisi Karmaşıklık Matrisleri ve Güven Kalibrasyonu', 'Görüntü (333) ve hasta grubu (192) düzeyinde hata dağılımları ve güven skoru analizi', 15)}
      <div class="content split-65-35">
        <div class="fig-box">
          <img src="{figs['cm_grid'].resolve().as_uri()}" alt="Karmaşıklık Matrisleri" />
        </div>
        <div class="col-stack" style="display:flex; gap:0.14in;">
          <div class="card">
            <h3>Matris ve Hata Analizi</h3>
            <ul class="compact-list">{s14_lis}</ul>
          </div>
          <div class="fig-box flex-1">
            <img src="{figs['conf_cal'].resolve().as_uri()}" alt="Güven Kalibrasyonu" />
          </div>
        </div>
      </div>
    </div>
    """)

    # 15. Slide 15 (Grad-CAM & Prototypes)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Grad-CAM Görselleştirme ve Masaüstü / Mobil Prototip Entegrasyonu', 'forward_features uzamsal aktivasyon haritaları ve klinik karar destek arayüzleri', 16)}
      <div class="content split-65-35">
        <div class="fig-box">
          <img src="{figs['gradcam'].resolve().as_uri()}" alt="Grad-CAM Karşılaştırma" />
        </div>
        {card_bullets('Grad-CAM & Prototipler', [
            ('Grad-CAM Yorumu', 'Isı haritaları modellerin doğrudan lezyon merkezine, sınırlarına ve pigment dokusuna odaklandığını göstermektedir.'),
            ('Performans Notu', s15_perf),
            ('Karar Destek Arayüzleri', 'PySide6 masaüstü uygulaması (app.py — hedef sınıf seçilebilir Grad-CAM + PNG rapor), FastAPI servisi (api.py) ve SwiftUI iOS uygulaması (ios/SkinScan) geliştirilmiştir.'),
        ])}
      </div>
    </div>
    """)

    # 16. Slide 16 (Why Best Model, Data Analysis & Training Strategy)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Neden En İyi Model, Neden Bu Veri Analizi ve Eğitim Stratejisi?', 'Model seçimi gerekçesi, hasta bazlı veri analizi tasarımı ve düzenlileştirilmiş eğitim pipeline’ı', 17)}
      <div class="content grid-3">
        {card_bullets('Neden En İyi Model?', [
            ('Tek Cümlelik Cevap', 'Klinik kullanım için önerilen 3’lü Ensemble’dır (AUC 0.9240, Hasta Acc %77.08); tekil model gerekiyorsa en hafif ve sınıf dengesi en iyi olan DenseNet-121 seçilir (%75.08 doğruluk, 6.96M param).'),
            ('Val Macro-F1 Seçimi: DenseNet-169', 'Doğrulama Macro-F1 (0.7102) ile seçilen modeldir; test Macro-F1’de DenseNet-121 (%68.62) ile neredeyse aynıdır (%68.65), DenseNet-121 ise %75.08 görüntü doğruluğu ve 6.96M parametre ile öne çıkar.'),
            ('Ensemble Üstünlüğü: AUC & Hasta Acc', '121 + 169 + 201 olasılık ortalaması, farklı derinliklerdeki öznitelikleri birleştirerek test ROC-AUC (%92.40) ve hasta bazlı doğrulukta (%77.08) tüm tekil modelleri geçer.'),
            ('Neden 201 Değil?', 'DenseNet-201 (18.1M) 2.217 görüntülük veri setinde 10. epoch’ta zirve yapıp erken aşırı öğrenmeye girdiğinden tekil seçimde geride kalmıştır.'),
        ])}
        {card_bullets('Veri Analizi Neden Böyle?', [
            ('Hasta Bazlı MILP Bölme', 'Aynı hastanın farklı lezyon fotoğraflarının Train/Test’e dağılmasını önleyerek %0 veri sızıntısı ve gerçekçi klinik test sağlar.'),
            ('MEL Dışlaması & Sınıf Dengesi', 'Yalnızca 52 örnekli MEL sınıfı istatistiksel gürültü yaratacağı için çıkarılmış; SCC (184) gibi azınlık sınıflar ağırlıklı kayıpla korunmuştur.'),
            ('Güven Kalibrasyonu', 'Yalnızca doğruluk değil, olasılık kalibrasyonu ve Malign→Benign kaçırma oranı da klinik güvenlik ölçütü olarak analiz edilmiştir.'),
        ])}
        {card_bullets('Nasıl ve Neden Böyle Eğitildi?', [
            ('Transfer Öğrenme + AdamW', 'ImageNet ön-eğitimli ağırlıklar, 224×224 giriş, AdamW + CosineAnnealingLR ile küçük tıbbi veri setinde kararlı yakınsama sağlanmıştır.'),
            ('Mixup / CutMix & Augmentasyon', 'AlbumentationsX geometrik/renk dönüşümleri ve Mixup/CutMix aşırı öğrenmeyi bastırarak doğrulama genellemesini artırmıştır.'),
            ('Macro-F1 Checkpoint Seçimi', 'Sınıf dengesizliğinde Accuracy yanıltıcı olduğu için en iyi ağırlık (best.pt) her zaman val Macro-F1’e göre seçilmiştir.'),
        ])}
      </div>
    </div>
    """)

    # 17. Slide 17 (Limitations)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Tartışma ve Sınırlılıklar', 'Veri kümesi, deney tasarımı ve uygulama düzeyindeki metodolojik kısıtlar', 18)}
      <div class="content grid-2">
        {card_bullets('Veri Kümesi ve Klinik Kısıtlar', [
            ('MEL Sınıfının Dışlanması', 'Ham verideki 52 melanom (MEL) örneği istatistiksel olarak yetersiz olduğundan çıkarılmıştır; mevcut model melanomu kapsamaz.'),
            ('Tek Merkez ve Eksik Metadata', 'Çalışma tek merkezli UFES Brezilya verisiyle yürütülmüştür; dış hastane doğrulaması yoktur ve metadata %35 eksiktir.'),
            ('SCC Azlığı ve Kalem İşaretleri', 'SCC yalnızca 184 görüntüdür (testte 28); bazı görüntülerdeki cerrahi kalem çizimleri modelin lezyon dışı ipuçlarına yönelme riskini doğurur.'),
        ])}
        {card_bullets('Modelleme ve Dağıtım Kısıtları', [
            ('Tek Çalıştırma (Seed=42)', 'Tüm modeller aynı ortak pipeline ile tek rastgele tohumla (seed=42) eğitilmiştir; çoklu tohum güven aralığı hesaplanmamıştır.'),
            ('Aşırı Öğrenme Eğilimi', 'Uzun eğitimde Train doğruluğu ~%89\'a çıkarken Validation ~%72–74 bandında sabitlenmektedir; en iyi val Macro-F1 seçimi zorunludur.'),
            ('Mobil Dağıtım Ortamı', 'iOS SwiftUI uygulaması (ios/SkinScan) cihaz içi CoreML/TorchScript yerine yerel ağdaki FastAPI (api.py) sunucusu üzerinden çıkarım yapar.'),
        ])}
      </div>
    </div>
    """)

    # 18. Slide 18 (Conclusion & Future Work)
    slides_html.append(f"""
    <div class="slide">
      {slide_header('BÖLÜM 5', 'Sonuç ve Gelecek Çalışma', 'Genel değerlendirme, klinik kullanım uyarısı ve ileri araştırma adımları', 19)}
      <div class="content grid-2">
        {card_bullets('Sonuç ve Klinik Uyarı', [
            ('Genel Bulgular', s17_genel),
            ('Açıklanabilir Prototip', 'Grad-CAM ısı haritaları içeren PySide6 masaüstü GUI (app.py), FastAPI sunucusu (api.py) ve SwiftUI iOS istemcisi tamamlanmıştır.'),
            ('Klinik Sorumluluk Uyarısı', 'Bu sistem eğitim amaçlı klinik karar destek aracıdır, tıbbi tanı koymaz; nihai tanı ve biyopsi kararı uzman hekime aittir.'),
        ])}
        {card_bullets('Gelecek Çalışma Önerileri', [
            ('Dış Doğrulama & Melanom (MEL)', 'ISIC / HAM10000 gibi bağımsız çok merkezli veri setleriyle melanom sınıfı dahil edilerek dış genelleme testinin yapılması.'),
            ('Çoklu Tohum ve Çapraz Doğrulama', 'Eşitlenmiş hiperparametrelerle çoklu tohum (multi-seed) veya 5-katlı hasta bazlı çapraz doğrulama ile güven aralığı hesaplanması.'),
            ('Artefakt Temizliği & Cihaz İçi Çıkarım', 'Cerrahi kalem işareti maskeleme, Focal Loss ile SCC başarımının artırılması ve iOS için CoreML / TorchScript Lite paketlemesi.'),
        ])}
      </div>
    </div>
    """)

    # 19. Slide 20 (Kapanış — kapak stiliyle aynı)
    slides_html.append(f"""
    <div class="slide cover-slide">
      <div class="cover-glow"></div>
      <div class="cover-body" style="flex:1;justify-content:center;align-items:center;text-align:center;gap:0.3in;">
        <div class="cover-pill">DERİN ÖĞRENME PROJESİ • PAD-UFES-20</div>
        <div class="cover-title" style="font-size:42pt;">Dinlediğiniz için<br><span>teşekkür ederim</span></div>
        <div class="cover-sub" style="max-width:9in;">Sorularınızı memnuniyetle yanıtlarım.<br>{esc(ctx["author"])} • {esc(ctx["student_id"])}</div>
      </div>
      <div class="cover-footer">
        <span>{esc(ctx["author"])} &nbsp;•&nbsp; {esc(ctx["student_id"])} &nbsp;•&nbsp; {esc(ctx["course"])}</span>
        <span>20 / 20</span>
      </div>
    </div>
    """)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<title>Derin Öğrenme Proje Sunumu — Cilt Lezyonu Sınıflandırma</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    color: #1e293b;
    background: #ffffff;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    background: #f0f3f7;
    position: relative;
  }}
  .slide:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  /* Cover Slide */
  .cover-slide {{
    background: linear-gradient(135deg, #0b0f19 0%, #151c31 60%, #1e1b4b 100%);
    color: #ffffff;
    justify-content: space-between;
  }}
  .cover-glow {{
    position: absolute;
    top: -1.5in;
    right: -1.2in;
    width: 5.5in;
    height: 5.5in;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(79,70,229,0.28) 0%, rgba(225,29,72,0.12) 45%, transparent 72%);
    pointer-events: none;
  }}
  .cover-body {{
    padding: 0.78in 0.85in 0.35in 0.85in;
    display: flex;
    flex-direction: column;
    gap: 0.24in;
    position: relative;
    z-index: 1;
  }}
  .cover-pill {{
    display: inline-block;
    align-self: flex-start;
    background: rgba(79, 70, 229, 0.22);
    border: 1px solid rgba(129, 140, 248, 0.45);
    color: #c7d2fe;
    font-size: 9.5pt;
    font-weight: 700;
    letter-spacing: 1.1px;
    padding: 5px 14px;
    border-radius: 999px;
  }}
  .cover-title {{
    font-size: 31pt;
    font-weight: 800;
    line-height: 1.16;
    letter-spacing: -0.3px;
    color: #ffffff;
  }}
  .cover-title span {{
    color: #818cf8;
  }}
  .cover-sub {{
    font-size: 13.5pt;
    line-height: 1.48;
    color: #cbd5e1;
    max-width: 10.6in;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.18in;
    margin-top: 0.16in;
  }}
  .kpi-card {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-top: 3px solid #4f46e5;
    border-radius: 10px;
    padding: 0.16in 0.18in;
  }}
  .kpi-val {{
    font-size: 22pt;
    font-weight: 800;
    color: #ffffff;
  }}
  .kpi-lbl {{
    font-size: 9.5pt;
    color: #94a3b8;
    margin-top: 3px;
  }}
  .cover-footer {{
    height: 0.50in;
    background: rgba(15, 23, 42, 0.85);
    border-top: 1px solid rgba(255,255,255,0.1);
    padding: 0 0.85in;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10.5pt;
    font-weight: 600;
    color: #cbd5e1;
  }}
  /* Header */
  .accent-strip {{
    height: 4px;
    background: linear-gradient(90deg, #4f46e5 0%, #e11d48 100%);
    flex-shrink: 0;
  }}
  .header {{
    background: #ffffff;
    color: #0f172a;
    padding: 0.14in 0.44in 0.12in 0.44in;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #e2e8f0;
    flex-shrink: 0;
  }}
  .header-top {{
    display: flex;
    align-items: center;
    gap: 0.12in;
  }}
  .sec-pill {{
    background: #eef2ff;
    color: #4338ca;
    border: 1px solid #c7d2fe;
    font-size: 8.5pt;
    font-weight: 800;
    padding: 3px 9px;
    border-radius: 6px;
    letter-spacing: 0.4px;
  }}
  .header-title {{
    font-size: 16.5pt;
    font-weight: 800;
    line-height: 1.2;
    color: #0f172a;
  }}
  .header-sub {{
    margin-top: 3px;
    font-size: 9.5pt;
    color: #64748b;
  }}
  .page-pill {{
    background: #f1f5f9;
    color: #334155;
    font-size: 9.5pt;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  /* Content area */
  .content {{
    flex: 1;
    padding: 0.24in 0.42in 0.26in 0.42in;
    display: flex;
    gap: 0.22in;
    overflow: hidden;
    min-height: 0;
  }}
  .col-stack {{
    flex-direction: column;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.24in;
  }}
  .split-38-62 {{
    display: grid;
    grid-template-columns: 0.39fr 0.61fr;
    gap: 0.22in;
  }}
  .split-62-38 {{
    display: grid;
    grid-template-columns: 0.62fr 0.38fr;
    gap: 0.20in;
  }}
  .split-68-32 {{
    display: grid;
    grid-template-columns: 0.68fr 0.32fr;
    gap: 0.20in;
  }}
  .split-65-35 {{
    display: grid;
    grid-template-columns: 0.66fr 0.34fr;
    gap: 0.20in;
  }}
  .flex-1 {{
    flex: 1;
    min-height: 0;
  }}
  .h-52 {{
    height: 2.95in;
    flex-shrink: 0;
  }}
  .h-46 {{
    height: 2.65in;
    flex-shrink: 0;
  }}
  /* Cards */
  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #4f46e5;
    border-radius: 10px;
    padding: 0.20in 0.24in;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .card.cream {{
    background: #fffbeb;
    border-color: #fde68a;
    border-left: 4px solid #f59e0b;
  }}
  .card h3 {{
    margin: 0 0 0.13in 0;
    font-size: 13.5pt;
    font-weight: 800;
    color: #0f243e;
  }}
  .card ul {{
    margin: 0;
    padding-left: 0.18in;
    display: flex;
    flex-direction: column;
    gap: 0.11in;
    font-size: 10.6pt;
    line-height: 1.42;
    color: #1e293b;
  }}
  .card ul.compact-list {{
    gap: 0.08in;
    font-size: 10.3pt;
  }}
  .card code {{
    background: #eef2f6;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 9.5pt;
    color: #0f243e;
  }}
  /* Figure containers */
  .fig-box {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.06in;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    min-height: 0;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    display: block;
  }}
  /* Tables */
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    background: #ffffff;
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(15, 36, 62, 0.05);
    font-size: 10pt;
    flex-shrink: 0;
  }}
  .data-table th {{
    background: #0f243e;
    color: #ffffff;
    font-weight: 700;
    padding: 8px 10px;
    text-align: center;
    border-right: 1px solid #1e3a5f;
  }}
  .data-table th:first-child {{
    text-align: left;
    padding-left: 14px;
  }}
  .data-table td {{
    padding: 7px 10px;
    text-align: center;
    border-bottom: 1px solid #e2e8f0;
    color: #1e293b;
  }}
  .data-table td:first-child {{
    text-align: left;
    padding-left: 14px;
  }}
  .data-table tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .data-table tr.highlight {{
    background: #e6f2f1 !important;
  }}
  .data-table tr.total-row {{
    background: #e9eff5 !important;
    font-weight: 700;
  }}
  .data-table tr.pending td {{
    color: #64748b;
    font-style: italic;
  }}
  .sub-fig {{
    margin-top: 0.10in;
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }}
  .sub-fig img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 6px;
    border: 1px solid #e2e8f0;
  }}
  .mini-conf {{
    margin-top: 0.12in;
    padding-top: 0.10in;
    border-top: 1px solid #e2e8f0;
  }}
  .mini-title {{
    font-size: 9.8pt;
    font-weight: 700;
    color: #0f243e;
  }}
  .mini-sub {{
    font-size: 8.6pt;
    color: #475569;
    margin: 2px 0 6px 0;
  }}
  .mini-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
  }}
  .mini-table th {{
    background: #0f243e;
    color: #ffffff;
    padding: 4px 6px;
    text-align: center;
  }}
  .mini-table td {{
    padding: 3px 6px;
    text-align: center;
    border-bottom: 1px solid #e2e8f0;
  }}
</style>
</head>
<body>
{"".join(slides_html)}
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description='19 slaytlık PDF sunumunu gerçek verilerden üret.')
    parser.add_argument('--data', type=Path, default=Path('Dataset'))
    parser.add_argument('--source', type=Path, default=Path('skin-cancer'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--out-dir', type=Path, default=Path('output/presentation'))
    parser.add_argument('--author', default='Yasin Karaçam')
    parser.add_argument('--student-id', default='Derin Öğrenme Projesi')
    parser.add_argument('--course', default='Derin Öğrenme Dersi')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--include-in-progress', action='store_true',
                        help='Eğitimi devam eden checkpointleri de değerlendir.')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_dir = args.data if args.data.is_absolute() else root / args.data
    source_dir = args.source if args.source.is_absolute() else root / args.source
    output_dir = args.output if args.output.is_absolute() else root / args.output
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    fig_dir = out_dir / 'figures'
    cache_dir = out_dir / 'cache'
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = device_for(args.device)
    manifest_df = pd.read_csv(data_dir / 'split_manifest.csv')
    meta_df = pd.read_csv(source_dir / 'metadata.csv')
    classes = ['ACK', 'BCC', 'NEV', 'SCC', 'SEK']

    raw_info = {
        'total_raw': len(meta_df),
        'n_patients': int(meta_df['patient_id'].nunique()),
        'n_lesions': int(meta_df['lesion_id'].nunique()),
        'biopsed_true': int((meta_df['biopsed'] == True).sum()),
        'gender_missing': int(meta_df['gender'].isna().sum()),
    }

    # Build Slide 6 split table rows
    inc = manifest_df[manifest_df['split'].isin(['train', 'validation', 'test'])].copy()
    split_rows = []
    for c in classes:
        sub = inc[inc['class'] == c]
        tr = sub[sub['split'] == 'train']
        va = sub[sub['split'] == 'validation']
        te = sub[sub['split'] == 'test']
        split_rows.append({
            'cls': c,
            'tr_img': len(tr), 'tr_pat': int(tr['group'].nunique()),
            'va_img': len(va), 'va_pat': int(va['group'].nunique()),
            'te_img': len(te), 'te_pat': int(te['group'].nunique()),
            'tot_img': len(sub), 'tot_pat': int(sub['group'].nunique()),
        })
    split_rows.append({
        'cls': 'TOPLAM',
        'tr_img': int((inc['split'] == 'train').sum()),
        'tr_pat': int(inc[inc['split'] == 'train']['group'].nunique()),
        'va_img': int((inc['split'] == 'validation').sum()),
        'va_pat': int(inc[inc['split'] == 'validation']['group'].nunique()),
        'te_img': int((inc['split'] == 'test').sum()),
        'te_pat': int(inc[inc['split'] == 'test']['group'].nunique()),
        'tot_img': len(inc),
        'tot_pat': int(inc['group'].nunique()),
    })

    # Find & evaluate models
    model_keys = [s['key'] for s in VARIANT_SPECS]
    runs = find_model_runs(output_dir, model_keys)
    eval_results = {}
    for spec in VARIANT_SPECS:
        k = spec['key']
        r = runs.get(k)
        if r is None:
            eval_results[k] = None
            continue
        ready = r['finished'] or args.include_in_progress
        if not ready:
            eval_results[k] = {
                'finished': False,
                'epochs_run': r['epochs_run'],
                'best_epoch': r['best_epoch'],
                'settings': r['settings'],
                'run_info': r,
                'val': None,
                'test': None,
            }
            continue
        val_df = get_predictions(r, data_dir, output_dir, cache_dir, 'validation', device)
        test_df = get_predictions(r, data_dir, output_dir, cache_dir, 'test', device)
        eval_results[k] = {
            'finished': True,
            'epochs_run': r['epochs_run'],
            'best_epoch': r['best_epoch'],
            'train_seconds': r['train_seconds'],
            'settings': r['settings'],
            'run_info': r,
            'history': r['history'],
            'val_df': val_df,
            'test_df': test_df,
            'val': compute_split_metrics(val_df, manifest_df, 'validation', classes),
            'test': compute_split_metrics(test_df, manifest_df, 'test', classes),
        }

    finished_list = [eval_results[s['key']] for s in VARIANT_SPECS if eval_results.get(s['key']) and eval_results[s['key']]['finished']]
    ensemble = None
    if len(finished_list) >= 2:
        ens_val_df = make_ensemble_df([item['val_df'] for item in finished_list])
        ens_test_df = make_ensemble_df([item['test_df'] for item in finished_list])
        ensemble = {
            'val': compute_split_metrics(ens_val_df, manifest_df, 'validation', classes),
            'test': compute_split_metrics(ens_test_df, manifest_df, 'test', classes),
        }

    # Generate Figures
    figs = {
        'samples': fig_dir / 'fig04_samples.png',
        'split_dist': fig_dir / 'fig06_split_dist.png',
        'densenet_scaling': fig_dir / 'fig07_densenet_scaling.png',
        'densenet_arch': fig_dir / 'fig08_densenet_arch.png',
        'roc_121': fig_dir / 'fig10_roc_pr_densenet121.png',
        'roc_169': fig_dir / 'fig11_roc_pr_densenet169.png',
        'roc_201': fig_dir / 'fig12_roc_pr_densenet201.png',
        'train_curves': fig_dir / 'fig12_train_curves.png',
        'curves_all': fig_dir / 'fig13_curves_all.png',
        'test_bars': fig_dir / 'fig13_test_bars.png',
        'per_class_f1': fig_dir / 'fig13_per_class_f1.png',
        'cm_grid': fig_dir / 'fig14_confusion_matrices.png',
        'conf_cal': fig_dir / 'fig14_confidence_calibration.png',
        'gradcam': fig_dir / 'fig15_gradcam.png',
    }

    plot_samples_grid(data_dir, manifest_df, figs['samples'])
    plot_split_distribution(manifest_df, figs['split_dist'])
    plot_densenet_scaling(eval_results, figs['densenet_scaling'])
    plot_densenet_arch(figs['densenet_arch'])

    for spec, fig_key in zip(VARIANT_SPECS, ['roc_121', 'roc_169', 'roc_201']):
        k = spec['key']
        res = eval_results.get(k)
        if res and res['finished']:
            plot_roc_pr_pair(spec['label'], res['val'], res['test'], classes, figs[fig_key])
        else:
            note = f'{spec["label"]} eğitimi şu an Epoch {res["epochs_run"]} aşamasında.' if res else f'{spec["label"]} henüz eğitilmedi.'
            plot_roc_pr_pair(spec['label'], None, None, classes, figs[fig_key], pending_note=note)

    # Train curves for DenseNet-201 if finished, else DenseNet-121
    if eval_results.get('densenet201') and eval_results['densenet201']['finished']:
        plot_train_curves(eval_results['densenet201']['history'], 'DenseNet-201', figs['train_curves'])
    elif eval_results.get('densenet121') and eval_results['densenet121']['finished']:
        plot_train_curves(eval_results['densenet121']['history'], 'DenseNet-121 (Referans)', figs['train_curves'])
    else:
        plot_roc_pr_pair('Eğitim Eğrileri', None, None, classes, figs['train_curves'], pending_note='Tamamlanmış eğitim geçmişi bekleniyor.')

    # Slide 13: tüm modellerin eğrileri — her model tam genişlikte bir satır
    curves_all = []
    for spec in VARIANT_SPECS:
        r = eval_results.get(spec['key'])
        if r and r['finished'] and isinstance(r.get('history'), pd.DataFrame) and not r['history'].empty:
            curves_all.append((spec['label'], r['history'], r['best_epoch']))
    if curves_all:
        plot_all_train_curves(curves_all, figs['curves_all'])
    else:
        plot_roc_pr_pair('Eğitim Eğrileri', None, None, classes, figs['curves_all'], pending_note='Tamamlanmış eğitim geçmisi bekleniyor.')

    plot_confusion_matrices(eval_results, classes, figs['cm_grid'])
    plot_per_class_f1_bars(eval_results, ensemble, classes, figs['per_class_f1'])
    finished_specs_main = [s for s in VARIANT_SPECS if eval_results.get(s['key']) and eval_results[s['key']]['finished']]
    if finished_specs_main:
        best_m = max(finished_specs_main, key=lambda s: eval_results[s['key']]['test']['accuracy'])
        plot_confidence_calibration(eval_results[best_m['key']]['test_df'], best_m['label'], figs['conf_cal'])
    else:
        plot_roc_pr_pair('Güven Kalibrasyonu', None, None, classes, figs['conf_cal'], pending_note='Tamamlanan model bekleniyor.')
    plot_gradcam_grid(eval_results, data_dir, classes, device, figs['gradcam'])

    html_path = out_dir / 'Sunum.html'
    pdf_path = out_dir / 'Sunum.pdf'
    html_text = render_html({
        'root': root,
        'analysis_dir': output_dir / 'analysis',
        'author': args.author,
        'student_id': args.student_id,
        'course': args.course,
        'figs': figs,
        'eval_results': eval_results,
        'ensemble': ensemble,
        'classes': classes,
        'split_rows': split_rows,
        'raw_info': raw_info,
    })
    html_path.write_text(html_text, encoding='utf-8')
    print(f'HTML oluşturuldu: {html_path}')

    chrome = find_chrome()
    if chrome is None:
        raise RuntimeError('Google Chrome / Chromium bulunamadı; PDF üretilemedi.')
    cmd = [
        str(chrome),
        '--headless=new',
        '--disable-gpu',
        '--no-sandbox',
        '--allow-file-access-from-files',
        f'--print-to-pdf={pdf_path.resolve()}',
        '--print-to-pdf-no-header',
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f'PDF oluşturuldu: {pdf_path}')


if __name__ == '__main__':
    main()
