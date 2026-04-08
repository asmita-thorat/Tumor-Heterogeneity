import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import scanpy as sc
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sc.settings.verbosity = 0

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="Tumor Heterogeneity", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    [data-testid="stMainBlockContainer"] {
        padding-left: 200px !important;
        padding-right: 5% !important;
        max-width: 100% !important;
    }

    body { background-color: #E6E6FA; }

    .header-box {
        position: fixed; top: 0; left: 0;
        width: 100%; height: 30vh;
        background-color: #000;
        background-image: linear-gradient(rgba(255,255,255,0.1), rgba(255,255,255,0.1)),
                          url('https://crukcambridgecentre.org.uk/sites/default/files/news/dr322%20Adobe%20Stock_261223719.png');
        background-size: cover; background-position: center;
        display: flex; align-items: center; justify-content: center;
        z-index: 2000;
    }

    .header-box h1 { color: white !important; font-size: 45px !important; font-weight: 800; margin: 0; }

    .floating-nav {
        position: fixed; left: 10px; top: 35vh;
        width: 120px;
        background: rgba(255,255,255,0.9);
        border: 1px solid #ccc; border-radius: 8px;
        padding: 20px 5px; z-index: 1500;
        display: flex; flex-direction: column; gap: 15px;
        box-shadow: 10px 0px 30px rgba(0,0,0,0.2);
    }

    .nav-item {
        color: black !important; text-decoration: none !important;
        font-weight: bold; font-size: 13px; text-align: center;
        text-transform: uppercase; padding: 10px 0;
        transition: 0.2s; display: block;
    }

    .nav-item:hover { background: rgba(0,0,0,0.05); border-radius: 4px; }

    .content-spacer { margin-top: 05vh; }
    .section { padding: 0px 0 100px 0; border-bottom: 1px solid #ccc; scroll-margin-top: 12vh; }

    div.stFileUploader section {
        background-color: #73b04a !important;
        border: 2px dashed #aaa !important;
        color: black !important;
    }

    p, li { line-height: 1.8; font-size: 1.15rem; color: black; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header-box"><h1>Tumor Heterogeneity</h1></div>', unsafe_allow_html=True)

st.markdown("""
<div class="floating-nav">
    <a href="#about"      class="nav-item">About</a>
    <a href="#upload"     class="nav-item">Upload</a>
    <a href="#umap"       class="nav-item">U-MAP</a>
    <a href="#dendrogram" class="nav-item">Dendrogram</a>
    <a href="#heatmap"    class="nav-item">Heatmap</a>
    <a href="#team"       class="nav-item">Team</a>
    <a href="#help"       class="nav-item">Help</a>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="content-spacer"></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ANALYSIS PIPELINE
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def run_pipeline(expr_file, meta_file):

    import zipfile

    if str(expr_file.name).endswith(".zip"):
        with zipfile.ZipFile(expr_file) as z:
            filename = z.namelist()[0]
            with z.open(filename) as f:
                df = pd.read_csv(f, sep=None, engine="python")
    else:
        df = pd.read_csv(expr_file, sep=None, engine="python", compression="infer")

    adata = sc.AnnData(df.T)
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)

    if str(meta_file.name).endswith(".zip"):
        with zipfile.ZipFile(meta_file) as z:
            filename = z.namelist()[0]
            with z.open(filename) as f:
                metadata = pd.read_csv(f, sep=None, engine="python", index_col=0)
    else:
        metadata = pd.read_csv(meta_file, sep=None, engine="python", compression="infer", index_col=0)

    adata.obs = metadata

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    adata = adata[adata.obs["total_counts"] > 100, :].copy()
    adata = adata[adata.obs["n_genes_by_counts"] > 200, :].copy()
    adata = adata[adata.obs["pct_counts_mt"] < 25, :].copy()

    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    adata = adata[:, adata.var.highly_variable].copy()
    adata.raw = adata
    sc.pp.scale(adata, max_value=10)

    sc.tl.pca(adata, svd_solver='arpack')
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=30)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=1.0, flavor='igraph', key_added='subclone_clusters')

    mal = adata[adata.obs['cell.types'] == 'Mal'].copy()
    counts = mal.obs['subclone_clusters'].value_counts()
    mal = mal[mal.obs['subclone_clusters'].isin(counts[counts > 1].index)].copy()

    sc.tl.dendrogram(mal, groupby='subclone_clusters')
    sc.tl.rank_genes_groups(mal, groupby='subclone_clusters', method='wilcoxon', use_raw=True)

    return mal, adata.n_obs


# ─────────────────────────────────────────────
# ABOUT
# ─────────────────────────────────────────────
st.markdown('<div id="about" class="section">', unsafe_allow_html=True)
st.header("About the Project")

st.markdown("""
1. This project explores tumor heterogeneity through single-cell transcriptomics.
2. We analyze cellular diversity to understand cancer evolution and therapy resistance.
3. Our pipeline processes raw sequencing data into functional biological insights.
""")

st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────────
st.markdown('<div id="upload" class="section">', unsafe_allow_html=True)
st.header("Upload Data")

expr_file = st.file_uploader(
    "Upload expression matrix (.csv / .csv.gz / .csv.zip)",
    type=["csv", "gz", "zip"]
)

meta_file = st.file_uploader(
    "Upload metadata file (.csv / .csv.gz / .csv.zip)",
    type=["csv", "gz", "zip"]
)

# ─────────────────────────────────────────────
# RUN PIPELINE
# ─────────────────────────────────────────────
if expr_file is not None and meta_file is not None:
    with st.spinner("Running pipeline..."):
        mal_adata, n_cells_qc = run_pipeline(expr_file, meta_file)
else:
    st.warning("Please upload both files.")
    st.stop()

# ─────────────────────────────────────────────
# UMAP
# ─────────────────────────────────────────────
st.markdown('<div id="umap" class="section">', unsafe_allow_html=True)
st.header("U-MAP")

fig_umap = sc.pl.umap(
    mal_adata,
    color='subclone_clusters',
    show=False,
    return_fig=True
)

st.pyplot(fig_umap)
plt.close(fig_umap)

st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TEAM (ONLY CHANGE: margin-top added)
# ─────────────────────────────────────────────
st.markdown('<div id="team" class="section" style="margin-top: 80px;">', unsafe_allow_html=True)
st.header("Team")

st.markdown("""
<style>
.team-container {
    display: flex;
    justify-content: center;
    align-items: stretch;
    gap: 40px;
    margin-top: 30px;
    flex-wrap: wrap;
}

.team-card {
    background: rgba(255,255,255,0.9);
    padding: 20px 30px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    width: 250px;
}

.team-card h3 {
    margin-bottom: 10px;
    color: black;
}

.team-card p {
    margin: 0;
    font-size: 14px;
}
</style>

<div class="team-container">
    <div class="team-card">
        <h3>Asmita Mohan Thorat</h3>
        <p>Email:<br>asmitathorat17@gmail.com</p>
    </div>

    <div class="team-card">
        <h3>Aakash Roy</h3>
        <p>Email:<br>royaakash2002@gmail.com</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
