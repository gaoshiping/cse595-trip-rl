#!/usr/bin/env python3
"""Synchronize only the separately authorized final-paper Overleaf project.

Bootstrap uploads a verified build to an empty template. Later pushes update
generated files only. Pull-manuscript performs a three-way, non-destructive
copy of collaborator edits before rebuilding locally. Dry runs do not fetch,
write, commit or push; they inspect the checkout currently on disk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
from urllib.parse import urlsplit
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PROJECT_ID="6ae65207374fe1802dbdf3c5"
GENERATED={"generated","tables","figures"}
SOURCE_SUFFIXES={".tex",".bib",".sty",".bst",".cls"}
IMAGE_SUFFIXES={".pdf",".png",".jpg",".jpeg",".eps"}
BUILD_STATUSES={"draft_partial_results","results_complete_manuscript_draft"}


class SyncError(RuntimeError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_name(name):
    """Reject traversal, hidden Git paths and unexpected build artifacts."""
    path=PurePosixPath(name)
    if (not isinstance(name,str) or "\\" in name or path.is_absolute() or
        not path.parts or any(p in ("","..",".git") or p.startswith(".") for p in path.parts) or
        str(path)!=name):
        raise SyncError("Unsafe or non-canonical source filename")
    return path


def generated(name):
    return checked_name(name).parts[0] in GENERATED


def allowed_source(name):
    path=checked_name(name)
    return path.suffix in SOURCE_SUFFIXES or (generated(name) and path.suffix in IMAGE_SUFFIXES)


def manuscript(name):
    return checked_name(name).suffix in SOURCE_SUFFIXES and not generated(name)


def read_file(base,name):
    path=base.joinpath(*checked_name(name).parts)
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
        raise SyncError(f"Source must be a regular project file: {name}")
    if not path.exists():
        return None
    if not path.is_file():
        raise SyncError(f"Source path is not a file: {name}")
    return path.read_bytes()


def validate_remote(url):
    """Only the exact new project over HTTPS is authorized, never the proposal."""
    try:
        value=urlsplit(url.strip())
        valid=(value.scheme=="https" and value.hostname=="git.overleaf.com" and
               value.username in (None,"git") and value.password is None and
               value.port in (None,443) and value.path.rstrip("/")=="/"+PROJECT_ID and
               not value.query and not value.fragment)
    except ValueError:
        valid=False
    if not valid:
        raise SyncError("Remote is not the authorized final-paper project (or contains embedded credentials)")


def git_environment():
    env=os.environ.copy()
    for name in list(env):
        if name in ("GIT_ASKPASS","SSH_ASKPASS") or name.startswith("VSCODE_GIT_ASKPASS"):
            env.pop(name,None)
    env["GIT_TERMINAL_PROMPT"]="0"
    return env


def safe_error(text):
    """Avoid echoing URL credentials or authorization headers in a Git error."""
    text=re.sub(r"https?://[^/\s]*@", "https://[redacted]@",text)
    text=re.sub(r"(?im)^.*(?:authorization:|bearer\s+).*$","[credential detail redacted]",text)
    return text[-1600:]


def git(checkout,args,check=True):
    command=["git","-c","core.askPass=","-c","credential.helper=",
             "-c","credential.helper=cache --timeout=86400",*args]
    try:
        result=subprocess.run(command,cwd=checkout,env=git_environment(),
                              text=True,capture_output=True,timeout=120)
    except subprocess.TimeoutExpired as error:
        raise SyncError(f"Git {args[0]} exceeded 120 seconds; no interactive prompt is allowed") from error
    if check and result.returncode:
        raise SyncError(f"Git {args[0]} failed (exit {result.returncode}): {safe_error(result.stderr)}")
    return result.stdout.strip() if check else result


def validate_checkout(checkout):
    if Path(git(checkout,["rev-parse","--show-toplevel"])).resolve()!=checkout.resolve():
        raise SyncError("--checkout must be the root of the cloned final-paper project")
    for option in (["remote","get-url","--all","origin"],
                   ["remote","get-url","--push","--all","origin"]):
        urls=git(checkout,option).splitlines()
        if len(urls)!=1:
            raise SyncError("Exactly one origin fetch/push URL is required")
        validate_remote(urls[0])
    if git(checkout,["status","--porcelain=v1","--untracked-files=all"]):
        raise SyncError("Checkout has local changes or untracked files; nothing will be overwritten")
    branch=git(checkout,["symbolic-ref","--quiet","--short","HEAD"])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*",branch) or ".." in branch:
        raise SyncError("A normal checked-out branch is required")
    return branch


def tracked_files(checkout):
    return [name for name in git(checkout,["ls-files","-z"]).split("\0") if name]


def load_state(root):
    path=root/"outputs/final_queue/overleaf_sync.json"
    if not path.exists():
        return None
    state=json.loads(path.read_text())
    if state.get("project_id")!=PROJECT_ID or not isinstance(state.get("source_files"),dict):
        raise SyncError("Sync state is not for the authorized final-paper project")
    for name,value in state["source_files"].items():
        if not allowed_source(name) or not re.fullmatch("[0-9a-f]{64}",value):
            raise SyncError("Sync state contains an invalid source fingerprint")
    return state


def refresh_checkout(checkout,branch,state,dry_run):
    """Fast-forward only; refuse to publish unrelated, locally authored commits."""
    if not dry_run:
        git(checkout,["fetch","--no-tags","origin"])
    remote_ref="refs/remotes/origin/"+branch
    git(checkout,["rev-parse","--verify",remote_ref])
    head=git(checkout,["rev-parse","HEAD"])
    ahead=int(git(checkout,["rev-list","--count",remote_ref+"..HEAD"]))
    if ahead and not (state and state.get("phase")=="push_pending" and state.get("commit")==head):
        raise SyncError("Checkout contains unpublished commits outside the recorded sync attempt")
    if not dry_run:
        git(checkout,["merge","--ff-only",remote_ref])
    return git(checkout,["rev-parse","HEAD"])


def validate_build(root):
    """Bind every copied source to the successful PDF and exact source ZIP."""
    marker_path=root/"results/final/paper_build.json"
    marker=json.loads(marker_path.read_text())
    pages=marker.get("main_text_pages")
    if marker.get("status") not in BUILD_STATUSES or isinstance(pages,bool) or not isinstance(pages,int) or not 1<=pages<=11:
        raise SyncError("Build has not passed compilation and the 11-page main-text limit")
    if marker.get("proposal_modified") is not False:
        raise SyncError("Build marker does not confirm the independent proposal was preserved")
    paper=root/"final_paper"
    pdf=read_file(paper,"main.pdf")
    if pdf is None or not pdf.startswith(b"%PDF-") or sha(pdf)!=marker.get("pdf_sha256"):
        raise SyncError("Compiled manuscript PDF is missing or differs from the verified build")
    zip_value=marker.get("source_zip")
    if not isinstance(zip_value,str):
        raise SyncError("Verified source ZIP is missing")
    archive=Path(zip_value)
    if not archive.is_absolute():
        archive=root/archive
    if not archive.resolve().is_relative_to(root.resolve()) or archive.is_symlink():
        raise SyncError("Source ZIP must belong to this project")
    if sha(archive.read_bytes())!=marker.get("zip_sha256"):
        raise SyncError("Source ZIP differs from the verified build")
    fingerprints=marker.get("source_files")
    if not isinstance(fingerprints,dict) or "main.tex" not in fingerprints:
        raise SyncError("Build marker has no complete source manifest")
    files={}
    for name,expected in fingerprints.items():
        if not allowed_source(name):
            raise SyncError(f"Build manifest contains an unsupported source: {name}")
        data=read_file(paper,name)
        if data is None or sha(data)!=expected:
            raise SyncError(f"Source changed after compilation: {name}; rebuild before syncing")
        files[name]=data
    with zipfile.ZipFile(archive) as bundle:
        infos=[i for i in bundle.infolist() if not i.is_dir()]
        if len(infos)!=len(files) or {i.filename for i in infos}!=set(files):
            raise SyncError("ZIP file list differs from the source manifest")
        for info in infos:
            if sha(bundle.read(info))!=fingerprints[info.filename]:
                raise SyncError("ZIP source differs from the source manifest: "+info.filename)
    return marker,files


def blank_template(checkout):
    """Accept only an empty project or Overleaf's empty Introduction template."""
    names=tracked_files(checkout)
    if not names:
        return True
    if set(names)!={"main.tex"}:
        return False
    text=read_file(checkout,"main.tex").decode("utf-8")
    text=re.sub(r"(?<!\\)%[^\n]*","",text)
    match=re.fullmatch(r"(.*?)\\begin\{document\}(.*?)\\end\{document\}\s*",text,flags=re.S)
    if not match:
        return False
    preamble,body=match.groups()
    preamble=re.sub(r"\\(?:documentclass|usepackage)(?:\[[^\]]*\])?\{[^{}]*\}","",preamble)
    preamble=re.sub(r"\\(?:title|author|date)\{[^{}]*\}","",preamble)
    body=re.sub(r"\\maketitle|\\section\*?\{Introduction\}","",body)
    return not preamble.strip() and not body.strip()


def plan_generated(checkout,files,baseline):
    """Check every target first; remote edits/deletions are never overwritten."""
    updates={}
    adopted={}
    for name,data in files.items():
        if not generated(name):
            continue
        current=read_file(checkout,name)
        current_hash=sha(current) if current is not None else None
        if name in baseline and current_hash!=baseline[name]:
            raise SyncError(f"Collaborator changed or removed generated file: {name}")
        if name not in baseline and current is not None and current!=data:
            raise SyncError(f"Unmanaged generated file already exists with different content: {name}")
        if current!=data:
            updates[name]=data
        adopted[name]=sha(data)
    return updates,adopted


def require_current_manuscript(checkout,files):
    """A remote edit after pull/build invalidates the locally compiled snapshot."""
    remote={name for name in tracked_files(checkout) if manuscript(name)}
    built={name for name in files if manuscript(name)}
    if remote!=built or any(read_file(checkout,name)!=files[name] for name in built):
        raise SyncError("Overleaf manuscript and compiled local manuscript differ; pull manuscript, resolve local edits, and rebuild before pushing")


def plan_pull(paper,remote_files,baseline):
    """Plan a three-way copy completely before writing any local manuscript."""
    before={name:value for name,value in baseline.items() if manuscript(name)}
    removed=set(before)-set(remote_files)
    if removed:
        raise SyncError("Remote manuscript deletion requires manual resolution: "+", ".join(sorted(removed)))
    updates,adopted,preserved={},{},[]
    for name,data in remote_files.items():
        local=read_file(paper,name)
        local_hash=sha(local) if local is not None else None
        remote_hash=sha(data)
        old=before.get(name)
        if old is None:
            if local is not None and local!=data:
                raise SyncError("New remote source conflicts with a local file: "+name)
            if local!=data:
                updates[name]=data
            adopted[name]=remote_hash
        elif remote_hash!=old:
            if local_hash not in (old,remote_hash):
                raise SyncError("Both local and remote manuscript changed: "+name)
            if local!=data:
                updates[name]=data
            adopted[name]=remote_hash
        elif local_hash!=old:
            preserved.append(name)
    return updates,adopted,preserved


def atomic_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",delete=False) as stream:
        stream.write(data);temporary=Path(stream.name)
    try:
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def write_updates(base,updates):
    for name,data in updates.items():
        # read_file also checks parent symlinks and path containment.
        read_file(base,name)
        atomic_write(base.joinpath(*checked_name(name).parts),data)


def save_state(root,state):
    atomic_write(root/"outputs/final_queue/overleaf_sync.json",
                 (json.dumps(state,indent=2,ensure_ascii=False)+"\n").encode())


def next_state(previous,checkout,head,adopted,operation,phase="synced"):
    result=dict(previous or {})
    result.update(project_id=PROJECT_ID,checkout=str(checkout),commit=head,
                  at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),phase=phase,
                  last_operation=operation,
                  source_files=dict(result.get("source_files",{}),**adopted))
    return result


def synchronize(root,checkout,bootstrap=False,pull_manuscript=False,dry_run=False):
    root,checkout=root.resolve(),checkout.resolve()
    if bootstrap and pull_manuscript:
        raise SyncError("--bootstrap and --pull-manuscript are mutually exclusive")
    branch=validate_checkout(checkout)
    state=load_state(root)
    if state is None and not bootstrap:
        raise SyncError("Previous sync state is missing; default sync/pull requires a successful bootstrap")
    if bootstrap and state is not None:
        raise SyncError("Bootstrap is initial-only; use normal sync for an existing or pending upload")
    if pull_manuscript and state.get("phase")=="push_pending":
        raise SyncError("Complete the recorded pending push before pulling manuscript edits")
    marker,files=(None,None) if pull_manuscript else validate_build(root)
    head=refresh_checkout(checkout,branch,state,dry_run)
    if pull_manuscript:
        names=[n for n in tracked_files(checkout) if manuscript(n)]
        remote={n:read_file(checkout,n) for n in names}
        updates,adopted,preserved=plan_pull(root/"final_paper",remote,state["source_files"])
        plan={"mode":"pull_manuscript","dry_run":dry_run,"remote_refreshed":not dry_run,
              "copy_to_local":sorted(updates),"already_matching_or_copied":sorted(adopted),
              "local_edits_preserved":sorted(preserved),"commit":head,"push":False}
        if not dry_run:
            write_updates(root/"final_paper",updates)
            save_state(root,next_state(state,checkout,head,adopted,"pull_manuscript"))
        return plan
    if bootstrap:
        if not blank_template(checkout):
            raise SyncError("Bootstrap requires an empty template; existing manuscript content is preserved")
        updates={n:data for n,data in files.items() if read_file(checkout,n)!=data}
        adopted={n:sha(data) for n,data in files.items()}
    else:
        require_current_manuscript(checkout,files)
        updates,adopted=plan_generated(checkout,files,state["source_files"])
    plan={"mode":"bootstrap" if bootstrap else "generated_only","dry_run":dry_run,
          "remote_refreshed":not dry_run,"copy_to_checkout":sorted(updates),
          "build_status":marker["status"],"built_at_utc":marker.get("built_at_utc"),
          "main_text_pages":marker["main_text_pages"],"commit_before":head,
          "delete_files":[],"push":bool(updates or (state and state.get("phase")=="push_pending"))}
    if dry_run:
        return plan
    write_updates(checkout,updates)
    if updates:
        git(checkout,["add","--",*sorted(updates)])
        staged=set(filter(None,git(checkout,["diff","--cached","--name-only","-z"]).split("\0")))
        if staged!=set(updates):
            raise SyncError("Staged files differ from the reviewed update plan; push stopped")
        message="Initialize verified final paper" if bootstrap else "Update verified generated paper results"
        git(checkout,["commit","-m",message])
        head=git(checkout,["rev-parse","HEAD"])
    for name,expected in adopted.items():
        data=read_file(checkout,name)
        if data is None or sha(data)!=expected:
            raise SyncError("Checkout changed during sync; push stopped")
    if git(checkout,["status","--porcelain=v1","--untracked-files=all"]):
        raise SyncError("Checkout changed during commit; push stopped")
    pending=next_state(state,checkout,head,adopted,plan["mode"],"push_pending" if plan["push"] else "synced")
    pending["build_source_files"]=dict(marker["source_files"])
    pending["build_pdf_sha256"]=marker["pdf_sha256"]
    pending["build_zip_sha256"]=marker["zip_sha256"]
    save_state(root,pending)
    if plan["push"]:
        # Non-fast-forward races fail safely. A pending local commit is recorded
        # before network publication so a later normal sync can retry it.
        git(checkout,["push","origin","HEAD:refs/heads/"+branch])
    pending.update(phase="synced",at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                   last_push_commit=head)
    save_state(root,pending)
    plan["commit_after"]=head
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=ROOT)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--bootstrap",action="store_true",help="Initially populate an empty template with all verified source")
    mode.add_argument("--pull-manuscript",action="store_true",help="Pull collaborator source edits locally; no build check or push")
    parser.add_argument("--dry-run",action="store_true",help="Inspect the current checkout only; no fetch, copy, commit, state write or push")
    args=parser.parse_args()
    try:
        plan=synchronize(args.root,args.checkout,args.bootstrap,args.pull_manuscript,args.dry_run)
    except (SyncError,OSError,ValueError,zipfile.BadZipFile) as error:
        raise SystemExit("Overleaf sync stopped: "+safe_error(str(error)))
    print(json.dumps(plan,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
