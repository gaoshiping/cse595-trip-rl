"""CPU-only Overleaf sync tests. Network fetch/push are always mocked."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import sync_final_overleaf as sync

BLANK=r"""\documentclass{article}
\usepackage{graphicx} % Required for inserting images
\title{CSE595 Group 2 — Final Paper}
\author{Shiping Gao}
\date{October 2026}
\begin{document}
\maketitle
\section{Introduction}
\end{document}
"""


class OverleafSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.paper=self.root/"final_paper";self.paper.mkdir()
        self.checkout=self.root/"checkout";self.checkout.mkdir()
        self.run_git("init")
        self.run_git("symbolic-ref","HEAD","refs/heads/main")
        self.run_git("config","user.name","CPU Sync Test")
        self.run_git("config","user.email","sync-test@example.invalid")
        self.run_git("remote","add","origin","https://git@git.overleaf.com/"+sync.PROJECT_ID)
        (self.checkout/"main.tex").write_text(BLANK)
        self.commit_remote("Empty template")
        self.files={"main.tex":BLANK.replace(r"\section{Introduction}",r"\section{Introduction}"+"\nResearch text.").encode(),
                    "sections/intro.tex":b"Initial introduction.\n",
                    "generated/result.tex":b"Initial result.\n",
                    "figures/chart.pdf":b"%PDF-1.4 test chart\n"}
        self.build()
        actual_git=sync.git
        self.network=[]
        def network_stub(checkout,args,check=True):
            if args[0] in ("fetch","push"):
                self.network.append(list(args))
                return ""
            return actual_git(checkout,args,check)
        self.mock=patch.object(sync,"git",side_effect=network_stub)
        self.mock.start();self.addCleanup(self.mock.stop)

    def run_git(self,*args):
        return subprocess.run(["git",*args],cwd=self.checkout,check=True,text=True,
                              capture_output=True).stdout.strip()

    def commit_remote(self,message):
        self.run_git("add",".");self.run_git("commit","-m",message)
        self.run_git("update-ref","refs/remotes/origin/main",self.run_git("rev-parse","HEAD"))

    def build(self):
        for name,data in self.files.items():
            path=self.paper/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        pdf=b"%PDF-1.4 compiled test fixture\n";(self.paper/"main.pdf").write_bytes(pdf)
        archive=self.root/"verified.zip"
        with zipfile.ZipFile(archive,"w") as out:
            for name,data in self.files.items():out.writestr(name,data)
        marker={"status":"draft_partial_results","built_at_utc":"2026-10-31T19:00:00+00:00",
                "main_text_pages":8,"proposal_modified":False,"pdf_sha256":sync.sha(pdf),
                "source_zip":str(archive),"zip_sha256":sync.sha(archive.read_bytes()),
                "source_files":{n:sync.sha(v) for n,v in self.files.items()}}
        path=self.root/"results/final/paper_build.json";path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(marker))

    def bootstrap(self):
        sync.synchronize(self.root,self.checkout,bootstrap=True)
        # A successful mocked push advances the remote reference for later tests.
        self.run_git("update-ref","refs/remotes/origin/main",self.run_git("rev-parse","HEAD"))

    def test_only_new_project_without_embedded_credentials_is_accepted(self):
        sync.validate_remote("https://git@git.overleaf.com/"+sync.PROJECT_ID)
        for url in ("https://git@git.overleaf.com/6ae3a522487fd37893b5f202",
                    "https://git:secret@git.overleaf.com/"+sync.PROJECT_ID,
                    "https://git.overleaf.com.evil.invalid/"+sync.PROJECT_ID):
            with self.assertRaises(sync.SyncError):sync.validate_remote(url)

    def test_bootstrap_dry_run_has_no_network_or_file_mutation(self):
        before=self.run_git("rev-parse","HEAD")
        plan=sync.synchronize(self.root,self.checkout,bootstrap=True,dry_run=True)
        self.assertEqual(set(plan["copy_to_checkout"]),set(self.files))
        self.assertFalse(self.network)
        self.assertEqual(before,self.run_git("rev-parse","HEAD"))
        self.assertEqual((self.checkout/"main.tex").read_text(),BLANK)
        self.assertFalse((self.root/"outputs/final_queue/overleaf_sync.json").exists())

    def test_changed_source_pdf_zip_or_page_gate_rejected(self):
        (self.paper/"generated/result.tex").write_text("Changed after build")
        with self.assertRaisesRegex(sync.SyncError,"Source changed"):
            sync.validate_build(self.root)
        self.build();(self.paper/"main.pdf").write_bytes(b"%PDF-different")
        with self.assertRaisesRegex(sync.SyncError,"PDF"):
            sync.validate_build(self.root)
        self.build();(self.root/"verified.zip").write_bytes(b"not the verified archive")
        with self.assertRaisesRegex(sync.SyncError,"ZIP"):
            sync.validate_build(self.root)
        self.build();p=self.root/"results/final/paper_build.json";x=json.loads(p.read_text())
        x["main_text_pages"]=12;p.write_text(json.dumps(x))
        with self.assertRaisesRegex(sync.SyncError,"11-page"):
            sync.validate_build(self.root)

    def test_dirty_or_nonblank_checkout_is_not_bootstrapped(self):
        (self.checkout/"notes.txt").write_text("untracked")
        with self.assertRaisesRegex(sync.SyncError,"local changes"):
            sync.synchronize(self.root,self.checkout,bootstrap=True)
        (self.checkout/"notes.txt").unlink()
        (self.checkout/"main.tex").write_text(BLANK.replace(r"\section{Introduction}","Existing manuscript."))
        self.commit_remote("Existing paper")
        with self.assertRaisesRegex(sync.SyncError,"empty template"):
            sync.synchronize(self.root,self.checkout,bootstrap=True)

    def test_default_only_adds_or_updates_generated_sources(self):
        self.bootstrap()
        manuscript=(self.checkout/"main.tex").read_bytes()
        self.files["generated/result.tex"]=b"Updated result.\n"
        self.files["tables/new_result.tex"]=b"New verified table.\n"
        self.build()
        plan=sync.synchronize(self.root,self.checkout)
        self.assertEqual(set(plan["copy_to_checkout"]),{"generated/result.tex","tables/new_result.tex"})
        self.assertEqual(manuscript,(self.checkout/"main.tex").read_bytes())
        self.assertFalse((self.checkout/"main.pdf").exists())
        self.assertTrue(self.network[-1][0]=="push")

    def test_pull_preserves_generated_baseline_then_manual_generated_edit_blocks_push(self):
        self.bootstrap()
        old_state=sync.load_state(self.root)
        (self.checkout/"sections/intro.tex").write_bytes(b"Collaborator introduction.\n")
        (self.checkout/"generated/result.tex").write_bytes(b"Hand edited result.\n")
        self.commit_remote("Collaborator changes")
        self.network.clear()
        plan=sync.synchronize(self.root,self.checkout,pull_manuscript=True)
        self.assertEqual(plan["copy_to_local"],["sections/intro.tex"])
        self.assertEqual((self.paper/"sections/intro.tex").read_bytes(),b"Collaborator introduction.\n")
        self.assertEqual(sync.load_state(self.root)["source_files"]["generated/result.tex"],
                         old_state["source_files"]["generated/result.tex"])
        self.assertFalse(any(a[0]=="push" for a in self.network))
        self.files["sections/intro.tex"]=b"Collaborator introduction.\n";self.build()
        with self.assertRaisesRegex(sync.SyncError,"Collaborator changed"):
            sync.synchronize(self.root,self.checkout)
        self.assertEqual((self.checkout/"generated/result.tex").read_bytes(),b"Hand edited result.\n")

    def test_remote_manuscript_changed_after_build_requires_rebuild(self):
        self.bootstrap()
        (self.checkout/"sections/intro.tex").write_bytes(b"New remote text.\n")
        self.commit_remote("New manuscript")
        with self.assertRaisesRegex(sync.SyncError,"compiled local manuscript differ"):
            sync.synchronize(self.root,self.checkout)

    def test_pull_validates_all_conflicts_before_any_local_write(self):
        self.bootstrap()
        original=(self.paper/"main.tex").read_bytes()
        (self.checkout/"main.tex").write_bytes(original+b"\nRemote main change.\n")
        (self.checkout/"sections/intro.tex").write_bytes(b"Remote introduction.\n")
        self.commit_remote("Remote changes")
        (self.paper/"sections/intro.tex").write_bytes(b"Local introduction.\n")
        with self.assertRaisesRegex(sync.SyncError,"Both local and remote"):
            sync.synchronize(self.root,self.checkout,pull_manuscript=True)
        self.assertEqual((self.paper/"main.tex").read_bytes(),original)

    def test_remote_deletion_and_missing_sync_state_stop(self):
        with self.assertRaisesRegex(sync.SyncError,"state is missing"):
            sync.synchronize(self.root,self.checkout)
        self.bootstrap()
        (self.checkout/"sections/intro.tex").unlink();self.commit_remote("Remote deletion")
        with self.assertRaisesRegex(sync.SyncError,"deletion"):
            sync.synchronize(self.root,self.checkout,pull_manuscript=True)
        self.assertTrue((self.paper/"sections/intro.tex").exists())

    def test_new_remote_source_conflicts_only_when_local_content_differs(self):
        path=self.paper/"sections/new.tex";path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"Local new section")
        with self.assertRaisesRegex(sync.SyncError,"New remote source conflicts"):
            sync.plan_pull(self.paper,{"sections/new.tex":b"Remote new section"},{})
        updates,adopted,preserved=sync.plan_pull(self.paper,{"sections/new.tex":b"Local new section"},{})
        self.assertEqual(updates,{})
        self.assertIn("sections/new.tex",adopted)


if __name__=="__main__":
    unittest.main()
