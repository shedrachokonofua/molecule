// molgit: the git commands go-git/cli (gogit) lacks, as thin wrappers over
// the go-git library. THROWAWAY spike for molecule.
//
//	molgit status          porcelain-style status of the worktree
//	molgit log [-n N]      commits reachable from HEAD, newest first
//	molgit diff            unified diff of the worktree against HEAD
//	molgit diff A B        unified diff between two revisions
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	"github.com/aymanbagabas/go-udiff"
	git "github.com/go-git/go-git/v6"
	"github.com/go-git/go-git/v6/plumbing"
	"github.com/go-git/go-git/v6/plumbing/object"
)

func main() {
	if len(os.Args) < 2 {
		fail("usage: molgit status|log|diff")
	}
	repo, err := git.PlainOpenWithOptions(".", &git.PlainOpenOptions{DetectDotGit: true})
	check(err)
	switch os.Args[1] {
	case "status":
		status(repo)
	case "log":
		fs := flag.NewFlagSet("log", flag.ExitOnError)
		n := fs.Int("n", 0, "max commits (0 = all)")
		check(fs.Parse(os.Args[2:]))
		log(repo, *n)
	case "diff":
		switch len(os.Args) {
		case 2:
			worktreeDiff(repo)
		case 4:
			revDiff(repo, os.Args[2], os.Args[3])
		default:
			fail("usage: molgit diff [A B]")
		}
	default:
		fail("unknown command " + os.Args[1])
	}
}

func status(repo *git.Repository) {
	wt, err := repo.Worktree()
	check(err)
	st, err := wt.Status()
	check(err)
	paths := make([]string, 0, len(st))
	for p, s := range st {
		if s.Staging == git.Unmodified && s.Worktree == git.Unmodified {
			continue
		}
		paths = append(paths, p)
	}
	sort.Strings(paths)
	for _, p := range paths {
		fmt.Printf("%c%c %s\n", st[p].Staging, st[p].Worktree, p)
	}
}

func log(repo *git.Repository, max int) {
	head, err := repo.Head()
	check(err)
	iter, err := repo.Log(&git.LogOptions{From: head.Hash()})
	check(err)
	count := 0
	check(iter.ForEach(func(c *object.Commit) error {
		if max > 0 && count == max {
			return io.EOF
		}
		count++
		subject, _, _ := strings.Cut(c.Message, "\n")
		fmt.Printf("%s %s <%s> %s\n", c.Hash.String()[:7], c.Author.When.Format("2006-01-02"), c.Author.Name, subject)
		return nil
	}))
}

func commit(repo *git.Repository, rev string) *object.Commit {
	h, err := repo.ResolveRevision(plumbing.Revision(rev))
	check(err)
	c, err := repo.CommitObject(*h)
	check(err)
	return c
}

func revDiff(repo *git.Repository, a, b string) {
	patch, err := commit(repo, a).Patch(commit(repo, b))
	check(err)
	fmt.Print(patch.String())
}

// worktreeDiff diffs every changed or untracked file on disk against HEAD;
// go-git has no worktree-diff API, so contents are compared directly.
func worktreeDiff(repo *git.Repository) {
	wt, err := repo.Worktree()
	check(err)
	st, err := wt.Status()
	check(err)
	head, err := repo.Head()
	check(err)
	headCommit, err := repo.CommitObject(head.Hash())
	check(err)
	tree, err := headCommit.Tree()
	check(err)
	paths := make([]string, 0, len(st))
	for p, s := range st {
		if s.Worktree != git.Unmodified || s.Staging != git.Unmodified {
			paths = append(paths, p)
		}
	}
	sort.Strings(paths)
	for _, p := range paths {
		before := ""
		if f, err := tree.File(p); err == nil {
			before, err = f.Contents()
			check(err)
		}
		after := ""
		if data, err := os.ReadFile(p); err == nil {
			after = string(data)
		}
		if before == after {
			continue
		}
		fmt.Print(udiff.Unified("a/"+p, "b/"+p, before, after))
	}
}

func check(err error) {
	if err != nil && err != io.EOF {
		fail(err.Error())
	}
}

func fail(msg string) {
	fmt.Fprintln(os.Stderr, "molgit:", msg)
	os.Exit(1)
}
