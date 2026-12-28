"""Place of death in South Korea, 2001-2025: analysis code.

Input : Statistics Korea MDIS cause-of-death annual microdata (type A), merged to one
        parquet file. The microdata are not redistributed here.
Usage : DEATHS_PARQUET=/path/to/file.parquet python analysis.py [output_dir]
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results"); OUT.mkdir(exist_ok=True)

PROV = {11: "Seoul", 21: "Busan", 22: "Daegu", 23: "Incheon", 24: "Gwangju", 25: "Daejeon",
        26: "Ulsan", 29: "Sejong", 31: "Gyeonggi", 32: "Gangwon", 33: "Chungbuk",
        34: "Chungnam", 35: "Jeonbuk", 36: "Jeonnam", 37: "Gyeongbuk", 38: "Gyeongnam", 39: "Jeju"}
BREAKS = [("ltci", 200807), ("lst", 201802), ("covid", 202003), ("post", 202305)]


def load():
    cols = ["연도", "사망자주소행정구역시도코드", "사망연월일", "사망장소코드", "사망자혼인상태코드",
            "교육정도코드", "성별코드", "사망각세연령(결측값999포함)", "사망원인1코드"]
    d = pd.read_parquet(os.environ["DEATHS_PARQUET"], columns=cols)
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    x = pd.DataFrame()
    x["yr"] = num("연도").astype(int)
    x["mo"] = pd.to_numeric(d["사망연월일"].astype(str).str[4:6], errors="coerce").fillna(6).astype(int).clip(1, 12)
    x["ym"] = x.yr * 100 + x.mo
    age = num("사망각세연령(결측값999포함)")
    x["age"] = age.where(age.between(0, 120))
    pod = num("사망장소코드")
    x["pod"] = pod.fillna(99).astype(int)
    x["hosp"], x["home"] = (x["pod"] == 2), (x["pod"] == 1)
    x["nurs"] = (x["pod"] == 3)
    x["prov"] = num("사망자주소행정구역시도코드").map(PROV)
    x["sex"] = np.where(num("성별코드") == 1, "Male", "Female")
    edu = num("교육정도코드")
    x["edu"] = np.select([edu.isin([1, 2]), edu == 3, edu == 4, edu.isin([5, 6, 7])],
                         ["Elementary or less", "Middle school", "High school", "University or higher"], "Unknown")
    x["marital"] = num("사망자혼인상태코드").map({1: "Never married", 2: "Married", 3: "Divorced", 4: "Widowed"}).fillna("Unknown")
    c = d["사망원인1코드"].astype(str).str.strip().str.upper()
    ch, p3 = c.str[0], c.str[:3]
    x["cause"] = np.select(
        [(ch == "C") | ((ch == "D") & (p3 <= "D48")), ch == "I", ch == "J",
         (ch == "G") | p3.isin(["F01", "F02", "F03"]), ch == "R", ch.isin(list("STVWXY")), p3 == "U07"],
        ["Neoplasms", "Circulatory", "Respiratory", "Dementia or neurological", "Ill-defined",
         "External", "COVID-19"], "Other")
    return x


def annual(x):
    g = x.groupby("yr")
    t = pd.DataFrame({"deaths": g.size(), "hospital": g.hosp.mean() * 100, "home": g.home.mean() * 100,
                      "facility": g.nurs.mean() * 100, "mean_age": g.age.mean(), "median_age": g.age.median(),
                      "age80": g.age.apply(lambda a: (a.dropna() >= 80).mean() * 100),
                      "covid": g.cause.apply(lambda s: (s == "COVID-19").sum())})
    t.loc[t.index < 2004, "facility"] = np.nan
    t["other"] = 100 - t.hospital - t.home - t.facility.fillna(0)
    t.to_csv(OUT / "annual.csv")
    z = x[x.yr.isin([2001, 2025])].groupby(["cause", "yr"])
    pd.DataFrame({"n": z.size(), "hospital": z.hosp.mean() * 100, "home": z.home.mean() * 100,
                  "facility": z.nurs.mean() * 100}).to_csv(OUT / "cause_2001_2025.csv")


def monthly(x):
    m = x.groupby(["ym", "mo"]).agg(deaths=("pod", "size"), hosp=("hosp", "mean"),
                                    home=("home", "mean"), nurs=("nurs", "mean")).reset_index()
    for key, name in [("cancer", "Neoplasms"), ("dem", "Dementia or neurological"), ("circ", "Circulatory")]:
        g = x[x.cause == name].groupby("ym")[["hosp", "home", "nurs"]].mean().add_prefix(key + "_")
        m = m.merge(g, on="ym", how="left")
    for c in m.columns.difference(["ym", "mo", "deaths"]):
        m[c] *= 100
    m.to_csv(OUT / "monthly.csv", index=False)
    return m


def its(m, y, start=200101, end=202512, breaks=BREAKS):
    d = m[(m.ym >= start) & (m.ym <= end)].reset_index(drop=True)
    t = np.arange(len(d), dtype=float)
    X = {"const": np.ones(len(d)), "trend": t}
    for k in (1, 2):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * d.mo / 12)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * d.mo / 12)
    for name, ym in breaks:
        ind = (d.ym >= ym).to_numpy(float)
        X["step_" + name] = ind
        X["slope_" + name] = np.maximum(0, t - np.argmax(ind)) * ind
    r = sm.OLS(d[y].to_numpy(), pd.DataFrame(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    ci = r.conf_int()
    return [{"outcome": y, "term": k, "coef": r.params[k], "lo": ci.loc[k, 0], "hi": ci.loc[k, 1],
             "p": r.pvalues[k], "r2": r.rsquared, "months": len(d)} for k in r.params.index
            if k.startswith(("step", "slope"))]


def run_its(m):
    rows = []
    for y, start in [("hosp", 200101), ("home", 200101), ("nurs", 200401), ("cancer_hosp", 200101),
                     ("cancer_home", 200101), ("dem_nurs", 200401), ("circ_home", 200101)]:
        rows += its(m, y, start)
    pd.DataFrame(rows).to_csv(OUT / "its.csv", index=False)
    # Life-Sustaining Treatment Act: pre-pandemic window with the true and placebo dates
    rows = []
    for brk in [201502, 201602, 201702, 201802, 201902]:
        for y in ["hosp", "home", "cancer_hosp"]:
            for r in its(m, y, 201301, 202002, [("b", brk)]):
                if r["term"] == "step_b":
                    rows.append({**r, "break": brk})
    pd.DataFrame(rows).to_csv(OUT / "its_placebo.csv", index=False)


REF = {"age": "18–64", "sex": "Female", "marital": "Married", "edu": "High school",
       "cause": "Circulatory", "period": "2018–2019", "prov": "Seoul"}


def logit(df, event):
    g = df.groupby(list(REF), observed=True)[event].agg(["size", "sum"]).reset_index()
    X = pd.DataFrame({"const": np.ones(len(g))})
    for v, ref in REF.items():
        for lv in sorted(g[v].unique()):
            if lv != ref:
                X[f"{v}|{lv}"] = (g[v] == lv).astype(float)
    r = sm.GLM(np.column_stack([g["sum"], g["size"] - g["sum"]]), X, family=sm.families.Binomial()).fit(maxiter=100, tol=1e-10)
    ci = r.conf_int()
    return pd.DataFrame([{"variable": k.split("|")[0], "level": k.split("|")[1], "or": np.exp(r.params[k]),
                          "lo": np.exp(ci.loc[k, 0]), "hi": np.exp(ci.loc[k, 1]), "n": int(g["size"].sum()),
                          "events": int(g["sum"].sum())} for k in r.params.index if k != "const"])


def models(x):
    a = x[(x.yr >= 2004) & (x.age >= 18) & (x.cause != "External") & x["pod"].isin([1, 2, 3])
          & (x.marital != "Unknown") & (x.edu != "Unknown") & x.prov.notna()].copy()
    # left-closed bins: 18-64, 65-74, 75-84, 85 and older
    a["age"] = pd.cut(a.age, [18, 65, 75, 85, 121], right=False, labels=["18–64", "65–74", "75–84", "≥85"]).astype(str)
    a["period"] = pd.cut(a.yr, [2003, 2008, 2017, 2019, 2022, 2025],
                         labels=["2004–2008", "2009–2017", "2018–2019", "2020–2022", "2023–2025"]).astype(str)
    out = []
    for era, d in [("2004–2025", a), ("2018–2025", a[a.yr >= 2018])]:
        for site, code, col in [("home", 1, "home"), ("facility", 3, "nurs")]:
            r = logit(d[d["pod"].isin([2, code])], col)
            r.insert(0, "site", site); r.insert(0, "era", era); out.append(r)
    pd.concat(out).to_csv(OUT / "logit.csv", index=False)
    rec = a[a.yr >= 2018]
    g = rec.groupby("prov")
    pd.DataFrame({"n": g.size(), "hospital": g.hosp.mean() * 100, "home": g.home.mean() * 100,
                  "facility": g.nurs.mean() * 100}).to_csv(OUT / "province_2018_2025.csv")
    counts = {"all_deaths": len(x), "adult_model": len(a), "adult_model_2018": len(rec),
              "adults_2004_on_natural_known_site": int(((x.yr >= 2004) & (x.age >= 18) & (x.cause != "External") & x["pod"].isin([1, 2, 3])).sum()),
              "valid_age": int(x.age.notna().sum()),
              "widowed_female_pct": (a.sex[a.marital == "Widowed"] == "Female").mean() * 100}
    pd.Series(counts).to_csv(OUT / "counts.csv")


def ri_logit(df, event, nodes=21):
    """Logistic model with a normally distributed random intercept for province
    (maximum likelihood, adaptive Gauss-Hermite quadrature)."""
    from scipy.optimize import minimize
    from scipy.special import expit, logsumexp
    cov = [v for v in REF if v != "prov"]
    g = df.groupby(["prov"] + cov, observed=True)[event].agg(["size", "sum"]).reset_index()
    X = [np.ones(len(g))]
    for v in cov:
        for lv in sorted(g[v].unique()):
            if lv != REF[v]:
                X.append((g[v] == lv).to_numpy(float))
    X = np.column_stack(X)
    n, y = g["size"].to_numpy(float), g["sum"].to_numpy(float)
    idx = [np.flatnonzero(g.prov.to_numpy() == p) for p in sorted(g.prov.unique())]
    z, w = np.polynomial.hermite.hermgauss(nodes)
    mode = np.zeros(len(idx))

    def nll(theta):
        beta, s2 = theta[:-1], np.exp(2 * theta[-1])
        eta = X @ beta
        value, grad = 0.0, np.zeros(len(theta))
        for j, i in enumerate(idx):
            e, ni, yi, u = eta[i], n[i], y[i], mode[j]
            for _ in range(100):
                p = expit(e + u)
                h = np.sum(ni * p * (1 - p)) + 1 / s2
                step = (np.sum(yi - ni * p) - u / s2) / h
                u += np.clip(step, -1, 1)
                if abs(step) < 1e-10:
                    break
            mode[j] = u
            sd = 1 / np.sqrt(h)
            us = u + np.sqrt(2) * sd * z
            lp = e[None, :] + us[:, None]
            ll = lp @ yi - np.logaddexp(0, lp) @ ni - us ** 2 / (2 * s2) - 0.5 * np.log(2 * np.pi * s2)
            terms = ll + z ** 2 + np.log(w)
            total = logsumexp(terms)
            value -= total + np.log(np.sqrt(2) * sd)
            post = np.exp(terms - total)
            resid = yi[None, :] - ni[None, :] * expit(lp)
            grad[:-1] -= X[i].T @ (post @ resid)
            grad[-1] -= np.sum(post * (us ** 2 / s2 - 1))
        return value, grad

    start = sm.GLM(np.column_stack([y, n - y]), X, family=sm.families.Binomial()).fit().params
    theta0 = np.r_[start, np.log(0.5)]
    scale = 1.0 / n.sum()
    r = minimize(lambda t: tuple(v * scale for v in nll(t)), theta0, jac=True, method="BFGS",
                 options={"gtol": 1e-8, "maxiter": 2000})
    tau2 = float(np.exp(2 * r.x[-1]))
    return {"tau2": tau2, "icc": tau2 / (tau2 + np.pi ** 2 / 3),
            "mor": float(np.exp(np.sqrt(2 * tau2) * 0.6744897501960817)),
            "max_grad": float(np.abs(r.jac).max()), "n": int(n.sum()), "provinces": len(idx)}


def cohort(x, drop_unknown=True):
    a = x[(x.yr >= 2004) & (x.age >= 18) & (x.cause != "External") & x["pod"].isin([1, 2, 3])].copy()
    if drop_unknown:
        a = a[(a.marital != "Unknown") & (a.edu != "Unknown") & a.prov.notna()]
    a["prov"] = a.prov.fillna("Unknown")
    a["age"] = pd.cut(a.age, [18, 65, 75, 85, 121], right=False, labels=["18–64", "65–74", "75–84", "≥85"]).astype(str)
    a["period"] = pd.cut(a.yr, [2003, 2008, 2017, 2019, 2022, 2025],
                         labels=["2004–2008", "2009–2017", "2018–2019", "2020–2022", "2023–2025"]).astype(str)
    return a


def variation(x):
    a = cohort(x)
    rows = []
    for era, d in [("2018–2025", a[a.yr >= 2018]), ("2004–2025", a)]:
        for site, code, col in [("home", 1, "home"), ("facility", 3, "nurs")]:
            rows.append({"era": era, "site": site, **ri_logit(d[d["pod"].isin([2, code])], col)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "province_variation.csv", index=False)


def missing_data(x, m):
    """Unknown covariates kept as their own category, and unknown place of death
    removed from (or reassigned within) the denominators."""
    a = cohort(x, drop_unknown=False)
    out = []
    for era, d in [("2004–2025", a), ("2018–2025", a[a.yr >= 2018])]:
        for site, code, col in [("home", 1, "home"), ("facility", 3, "nurs")]:
            r = logit(d[d["pod"].isin([2, code])], col)
            r.insert(0, "site", site); r.insert(0, "era", era); out.append(r)
    pd.concat(out).to_csv(OUT / "logit_unknown_category.csv", index=False)
    k = x[x["pod"] != 99]
    g = k.groupby("yr")
    pd.DataFrame({"known": g.size(), "hospital": g.hosp.mean() * 100, "home": g.home.mean() * 100,
                  "facility": g.nurs.mean() * 100}).to_csv(OUT / "annual_known_place.csv")
    mk = k.groupby(["ym", "mo"]).agg(hosp=("hosp", "mean"), home=("home", "mean"), nurs=("nurs", "mean")).reset_index()
    for key, name in [("cancer", "Neoplasms"), ("dem", "Dementia or neurological"), ("circ", "Circulatory")]:
        g = k[k.cause == name].groupby("ym")[["hosp", "home", "nurs"]].mean().add_prefix(key + "_")
        mk = mk.merge(g, on="ym", how="left")
    mk[mk.columns.difference(["ym", "mo"])] *= 100
    rows = []
    for y, start in [("hosp", 200101), ("home", 200101), ("nurs", 200401), ("cancer_hosp", 200101),
                     ("cancer_home", 200101), ("dem_nurs", 200401), ("circ_home", 200101)]:
        rows += its(mk, y, start)
    pd.DataFrame(rows).to_csv(OUT / "its_known_place.csv", index=False)


if __name__ == "__main__":
    x = load()
    annual(x)
    m = monthly(x)
    run_its(m)
    models(x)
    variation(x)
    missing_data(x, m)
