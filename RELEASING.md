# Releasing TUPÃ2

How to publish TUPÃ2 on **PyPI** (`pip install tupa2`) and **conda-forge** (`conda install -c conda-forge tupa2`).

The order matters: conda-forge builds its package from the PyPI release, so PyPI comes first.

| Part | What | How often |
|---|---|---|
| [0](#part-0--prepare-the-repository) | Prepare the repository | once |
| [1](#part-1--create-the-accounts) | Create the PyPI and TestPyPI accounts | once |
| [2](#part-2--connect-pypi-to-github-trusted-publishing) | Connect PyPI to GitHub (trusted publishing) | once |
| [3](#part-3--practice-release-on-testpypi) | Practice release on TestPyPI | optional, before a release |
| [4](#part-4--release-on-pypi) | Release on PyPI | every release |
| [5](#part-5--add-tupa2-to-conda-forge-first-release-only) | Add TUPÃ2 to conda-forge | once (first release) |
| [6](#part-6--later-releases) | Later releases (2.0.1, 2.1.0, ...) | every release |
| [7](#part-7--troubleshooting) | Troubleshooting | when needed |

Files involved:

- `tupa2/__init__.py`: the version (`__version__ = "2.0.0"`), the only place it is written.
- `pyproject.toml`: package name, dependencies, the `tupa2` command, the optional `[fast]` (numba) and `[test]` extras.
- `.github/workflows/release.yml`: builds the package and uploads it to TestPyPI or PyPI.
- `.github/workflows/tests.yml`: runs the tests on Linux, macOS and Windows on every push.
- `conda-recipe/recipe.yaml`: reference copy of the conda-forge recipe.

---

## Part 0 — Prepare the repository

1. Put the current code on GitHub (branch `main` of `github.com/lasim-ufv/tupa2`) and push.
2. The repository must be **public**: conda-forge downloads from it, and the README images on the PyPI page are loaded from `raw.githubusercontent.com/lasim-ufv/tupa2/main/...`. (If the default branch is not called `main`, change those links in `README.md`.)
3. On GitHub, open the **Actions** tab and check that the latest **tests** run is green.
4. You need **admin** rights on `lasim-ufv/tupa2` (to create environments in Part 2).

### Check the package on your computer (recommended)

In a terminal, from the repository folder:

```bash
conda create -n tupa2-dev -c conda-forge python=3.13
conda activate tupa2-dev
python -m pip install -e ".[fast,test]"
python -m pytest
tupa2 -version
```

All tests should pass and the last command prints `TUPÃ2 2.0.0`.

---

## Part 1 — Create the accounts

PyPI and TestPyPI are separate websites with separate accounts. TestPyPI is a practice copy of PyPI: anything uploaded there can be thrown away.

1. **PyPI:** go to <https://pypi.org/account/register/>, create an account and confirm the e-mail.
2. Turn on **two-factor authentication** (PyPI requires it to publish): *Account settings → Two factor authentication*. An authenticator app (Google Authenticator, Authy, ...) or a security key works. Save the recovery codes somewhere safe.
3. **TestPyPI:** repeat steps 1–2 at <https://test.pypi.org/account/register/>.

---

## Part 2 — Connect PyPI to GitHub (trusted publishing)

With trusted publishing, PyPI accepts uploads from one specific GitHub workflow, so no password or token is stored anywhere. The project `tupa2` doesn't exist on PyPI yet, so you register a **pending publisher**; the project is created by the first upload.

### 2a. On PyPI

1. Log in at <https://pypi.org>, open *Your account → Publishing* (<https://pypi.org/manage/account/publishing/>).
2. Under **Add a new pending publisher**, choose the **GitHub** tab and fill in exactly:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `tupa2` |
   | Owner | `lasim-ufv` |
   | Repository name | `tupa2` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

3. Click **Add**.

### 2b. On TestPyPI

Same as 2a at <https://test.pypi.org/manage/account/publishing/>, with **Environment name** `testpypi`.

### 2c. On GitHub: create the two environments

1. Open `github.com/lasim-ufv/tupa2` → **Settings** → **Environments** → **New environment**.
2. Name it `pypi` → **Configure environment**.
3. Recommended: tick **Required reviewers** and add yourself → **Save protection rules**. GitHub will then wait for your click before uploading to PyPI, a last chance to stop a wrong release.
4. Create a second environment named `testpypi` (no protection needed).

The names must match Part 2a/2b exactly (`pypi`, `testpypi`, `release.yml`).

---

## Part 3 — Practice release on TestPyPI

1. On GitHub, open **Actions** → **release** (left column) → **Run workflow** → branch `main` → **Run workflow**.
2. Click the run that appears. Its jobs:
   - **Build sdist and wheel**: builds `tupa2-2.0.0.tar.gz` (source) and `tupa2-2.0.0-py3-none-any.whl` (wheel) and checks them.
   - **Install on ubuntu / macos / windows**: installs the wheel and runs `tupa2 -version` and `tupa2 -pymol`. If the macOS job fails (for example, "The job was not acquired by Runner", when GitHub has no macOS machine free), publishing goes on anyway: the package is the same on every system, and the **tests** workflow already covers macOS.
   - **Publish to TestPyPI**: uploads.
3. When all are green, open <https://test.pypi.org/project/tupa2/>. Check the page (README, images, links).
4. Install it from TestPyPI in a new environment (dependencies come from the real PyPI):

   ```bash
   conda create -n tupa2-testpypi python=3.13
   conda activate tupa2-testpypi
   python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "tupa2[fast]"
   tupa2 -version
   ```

   Then run one of your own analyses with `tupa2 -top ... -traj ... -config ...`.

### Test versions before the release

TestPyPI accepts each version number only once. For test rounds, use pre-release numbers: set `__version__ = "2.0.0a1"` in `tupa2/__init__.py`, then `2.0.0a2`, `2.0.0a3`, ... (or `2.0.0rc1`, `rc2`, ... for release candidates), commit, push and run the workflow again.

Pre-releases come *before* the final version (`2.0.0a1 < 2.0.0a2 < 2.0.0rc1 < 2.0.0`), and pip ignores them unless asked. To install one, give the exact number:

```bash
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "tupa2[fast]==2.0.0a2"
```

or ask for the newest pre-release with `--pre --upgrade` (only works if there is no final `2.0.0` on TestPyPI, which would count as newer; a TestPyPI release can be deleted under *Manage → Releases*):

```bash
python -m pip install --pre --upgrade --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "tupa2[fast]"
```

Set the version back to `"2.0.0"` before Part 4.

---

## Part 4 — Release on PyPI

A version published on PyPI can never be replaced, and a deleted version number can never be reused. Make sure the code on `main` is the one you want.

1. Check that `tupa2/__init__.py` says `__version__ = "2.0.0"` and that the **tests** workflow is green.
2. On GitHub: **Releases** (right column of the repository page) → **Draft a new release**.
3. **Choose a tag** → type `v2.0.0` → **Create new tag: v2.0.0 on publish**. Target: `main`.
   The tag must be `v` + the version in `tupa2/__init__.py`, or the workflow stops.
4. **Release title:** `TUPÃ2 2.0.0`. **Description:** the main changes (you can copy *What's new in TUPÃ2* from the README).
5. Click **Publish release**.
6. Open **Actions** → the new **release** run. If you set *Required reviewers*, click **Review deployments** → tick `pypi` → **Approve and deploy**.
7. When green, open <https://pypi.org/project/tupa2/>. Test it in a new environment:

   ```bash
   conda create -n tupa2-pypi python=3.13
   conda activate tupa2-pypi
   python -m pip install "tupa2[fast]"
   tupa2 -version
   ```

---

## Part 5 — Add TUPÃ2 to conda-forge (first release only)

conda-forge is run by volunteers on GitHub. A new package is added by a pull request to the **staged-recipes** repository; after review, conda-forge creates a repository just for TUPÃ2 (**tupa2-feedstock**), with you as maintainer, and the package appears on the conda-forge channel.

You need: the PyPI release from Part 4, your GitHub account (`mdpoleto`), git, and a terminal.

### 5a. Get the checksum of the PyPI release

conda-forge checks that the file it downloads is exactly the one you published.

1. Open <https://pypi.org/project/tupa2/#files>.
2. Next to `tupa2-2.0.0.tar.gz`, click **view hashes** and copy the **SHA256** value (64 characters).

### 5b. Fork and clone staged-recipes

1. Open <https://github.com/conda-forge/staged-recipes> and click **Fork** → **Create fork**. You now have `github.com/mdpoleto/staged-recipes`.
2. In a terminal:

   ```bash
   git clone https://github.com/mdpoleto/staged-recipes.git
   cd staged-recipes
   git checkout -b tupa2
   ```

### 5c. Add the recipe

1. Create the folder `recipes/tupa2/` and copy `conda-recipe/recipe.yaml` from the TUPÃ2 repository into it:

   ```bash
   mkdir recipes/tupa2
   cp /path/to/tupa2/conda-recipe/recipe.yaml recipes/tupa2/recipe.yaml
   ```

2. Open `recipes/tupa2/recipe.yaml` in a text editor:
   - check that `version: "2.0.0"` matches the PyPI release;
   - replace `REPLACE_WITH_THE_SHA256_OF_THE_PYPI_TAR_GZ` with the SHA256 from 5a;
   - you may delete the comment block at the top (the lines starting with `#` before `schema_version`).
3. Do not change anything else in staged-recipes (in particular, leave `recipes/example` alone).

What the recipe says, in short: download `tupa2-2.0.0.tar.gz` from PyPI; install it with pip into a package that works on every platform and Python version (`noarch: python`); create the `tupa2` command; require MDAnalysis, NumPy and tqdm (numba stays optional); test it by importing it, running `tupa2 -version` and `tupa2 -pymol`, and running the test suite.

### 5d. (Optional) Build it on your computer

conda-forge's CI builds the recipe anyway (5e), so this is only to catch errors before opening the pull request. Linux or macOS:

```bash
conda create -n rattler -c conda-forge rattler-build
conda activate rattler
printf 'python_min:\n  - "3.10"\n' > /tmp/variants.yaml
rattler-build build --recipe recipes/tupa2/recipe.yaml -c conda-forge --variant-config /tmp/variants.yaml
```

It ends with the tests passing and the path of the built `.conda` file. (`python_min` is set globally by conda-forge; the variants file only stands in for it locally. Do not add it to staged-recipes.)

### 5e. Open the pull request

1. Commit and push the recipe to your fork:

   ```bash
   git add recipes/tupa2/recipe.yaml
   git commit -m "Add tupa2"
   git push origin tupa2
   ```

2. Open `github.com/mdpoleto/staged-recipes`. GitHub shows **Compare & pull request** for the `tupa2` branch; click it. The pull request goes from `mdpoleto/staged-recipes:tupa2` to `conda-forge/staged-recipes:main`.
3. Title: `Add tupa2`. The description is a checklist; tick each item that applies (license file included, package builds from source, you are the maintainer, ...).
4. Click **Create pull request**.

### 5f. Wait for the checks, then ask for review

1. Bots lint the recipe and build it on Linux (noarch packages are built once). This takes about 15–30 minutes. Lint messages appear as comments.
2. If something fails, edit `recipes/tupa2/recipe.yaml` on your computer, then `git commit -am "Fix ..."` and `git push origin tupa2`; the checks run again. See Part 7.
3. When everything is green, add a comment asking for review, as the pull-request template says. For a Python package: `@conda-forge/help-python, ready for review!`
4. A volunteer reviews it, usually within days to a couple of weeks. Answer their comments the same way (edit, commit, push).

### 5g. After the merge

1. A bot creates **github.com/conda-forge/tupa2-feedstock**. GitHub sends you an invitation to the conda-forge organization (e-mail and notification). **Accept it**, or you can't merge updates later.
2. The package is uploaded about an hour after the feedstock's first build. Test it:

   ```bash
   conda create -n tupa2 -c conda-forge tupa2 numba
   conda activate tupa2
   tupa2 -version
   ```

3. The package page is <https://anaconda.org/conda-forge/tupa2>. You can add a conda-forge badge to the README:

   ```markdown
   [![conda-forge](https://img.shields.io/conda/vn/conda-forge/tupa2.svg)](https://anaconda.org/conda-forge/tupa2)
   ```

From now on, staged-recipes is no longer used for TUPÃ2; everything happens in tupa2-feedstock.

---

## Part 6 — Later releases

Example: releasing 2.0.1.

1. Change `__version__` in `tupa2/__init__.py` to `"2.0.1"`; update the README if needed. Commit and push to `main`; wait for the **tests** workflow to be green.
2. (Optional) Practice on TestPyPI (Part 3).
3. Publish a GitHub Release with tag `v2.0.1` (Part 4, steps 2–7). This publishes on PyPI.
4. **conda-forge:** within a few hours, a bot (`regro-cf-autotick-bot`) opens a pull request in **tupa2-feedstock** that changes the version and the SHA256. You get a notification.
   - If the dependencies in `pyproject.toml` changed (a new package, or a new minimum version), update the `requirements` section of `recipe/recipe.yaml` in that pull request accordingly (and keep `conda-recipe/recipe.yaml` in the TUPÃ2 repository in sync).
   - When its checks are green, click **Merge**. The new version is on conda-forge about an hour later.

Version numbers: `2.0.1` for bug fixes, `2.1.0` for new features, `3.0.0` for changes that break old configuration files or outputs.

---

## Part 7 — Troubleshooting

| Problem | Cause and fix |
|---|---|
| **release** run stops at *Check that the release tag matches the package version* | The tag isn't `v` + `__version__`. Delete the release and its tag on GitHub (*Releases* → the release → *Delete*; *Tags* → the tag → *Delete*), fix the version or the tag, and publish the release again. |
| Publish step fails with `invalid-publisher` | PyPI did not recognise the workflow: the owner, repository, workflow file name or environment name in Part 2 doesn't match exactly. Fix it on PyPI/TestPyPI and run the workflow again. |
| Publish step fails with `File already exists` | That version number is already on (Test)PyPI and can't be uploaded again. Use a new version number. |
| A job fails with *The job was not acquired by Runner of type hosted even after multiple attempts* | GitHub had no machine free for that system (most often macOS). Not a problem in TUPÃ2: click *Re-run jobs → Re-run failed jobs*, or wait a while. A macOS failure in **release** does not block publishing. |
| The release run waits and does nothing | The `pypi` environment needs your approval: *Review deployments* → *Approve and deploy*. |
| PyPI page shows broken images | The repository isn't public, or the default branch isn't `main`. The page can't be changed for an existing version; fix it for the next release. |
| conda-forge linter complains about `python_min` or `noarch` | Keep `python ${{ python_min }}.*` in `host`, `python >=${{ python_min }}` in `run`, and `python_version: ${{ python_min }}.*` in the tests, as in the recipe. |
| conda-forge build fails at `pip check` | A dependency in `pyproject.toml` is missing from the recipe's `run` list or has a different minimum version. Make them match. |
| conda-forge test fails | Open the CI log (the *Details* link next to the failing check) and look for the first error. The same tests run locally with `python -m pytest`. |
| Not sure what a reviewer means | Ask in the pull request; reviewers are used to first-time contributors. Help is also available at <https://conda-forge.org/docs/> and in the conda-forge Zulip chat. |
