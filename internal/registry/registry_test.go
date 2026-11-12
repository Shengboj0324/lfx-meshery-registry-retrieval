package registry

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const corpusRoot = "../../.upstream/meshery"

func needCorpus(t *testing.T) {
	t.Helper()
	if _, err := os.Stat(filepath.Join(corpusRoot, "models")); err != nil {
		t.Skip("corpus not fetched: run scripts/fetch_corpus.sh")
	}
}

func TestSplitCamel(t *testing.T) {
	for in, want := range map[string][]string{
		"HorizontalPodAutoscaler": {"Horizontal", "Pod", "Autoscaler"},
		"CSIDriver":               {"CSI", "Driver"},
		"HTTPRoute":               {"HTTP", "Route"},
		"Pod":                     {"Pod"},
		"GRPCRoute":               {"GRPC", "Route"},
	} {
		if got := SplitCamel(in); !reflect.DeepEqual(got, want) {
			t.Errorf("SplitCamel(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestComponentRecord(t *testing.T) {
	needCorpus(t)
	recs, err := LoadModel(corpusRoot, "kubernetes", "v1.37.1")
	if err != nil {
		t.Fatal(err)
	}
	var hpa *Record
	lists := 0
	for i := range recs {
		if recs[i].Kind == "HorizontalPodAutoscaler" {
			hpa = &recs[i]
		}
		if recs[i].IsList {
			lists++
		}
	}
	if hpa == nil {
		t.Fatal("no HorizontalPodAutoscaler")
	}
	if hpa.Key != "component:kubernetes@v1.37.1/HorizontalPodAutoscaler@autoscaling/v1" {
		t.Errorf("key = %s", hpa.Key)
	}
	// The top-level description is empty for Kubernetes components; the text
	// comes from schema.description and the spec fields.
	for _, want := range []string{"Horizontal Pod Autoscaler", "horizontal pod autoscaler", "targetCPUUtilizationPercentage", "scaleTargetRef"} {
		if !strings.Contains(hpa.Text, want) {
			t.Errorf("HPA text lacks %q:\n%s", want, hpa.Text)
		}
	}
	if lists != 73 {
		t.Errorf("%d *List kinds, want 73", lists)
	}
}

func TestRelationshipTypeComesFromContent(t *testing.T) {
	needCorpus(t)
	recs, err := LoadModel(corpusRoot, "kubernetes", "v1.37.1")
	if err != nil {
		t.Fatal(err)
	}
	misnamed := 0
	for _, r := range recs {
		if r.Type != Relationship {
			continue
		}
		base := filepath.Base(r.Source)
		if strings.HasPrefix(base, "edge-binding-") && r.RelType == "non-binding" {
			misnamed++
		}
		if !strings.Contains(r.Key, "."+r.RelType+"."+r.RelSubType+"/") {
			t.Errorf("key %s disagrees with content type %s/%s", r.Key, r.RelType, r.RelSubType)
		}
	}
	if misnamed == 0 {
		t.Error("expected files named edge-binding-* whose content says non-binding")
	}
	t.Logf("%d files named edge-binding-* declare non-binding", misnamed)
}

func TestKeysAreStableAndUnique(t *testing.T) {
	needCorpus(t)
	list, err := ReadCorpusList("../../corpus.txt")
	if err != nil {
		t.Fatal(err)
	}
	a, err := LoadCorpus(corpusRoot, list)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := LoadCorpus(corpusRoot, list)
	seen := map[string]bool{}
	for i := range a {
		if a[i].Key != b[i].Key || a[i].Text != b[i].Text {
			t.Fatalf("load is not deterministic at %d: %s vs %s", i, a[i].Key, b[i].Key)
		}
		if seen[a[i].Key] {
			t.Fatalf("duplicate key %s", a[i].Key)
		}
		seen[a[i].Key] = true
	}
	if len(a) != 371 {
		t.Errorf("%d records, want 371 (7 models, 215 components, 149 relationships)", len(a))
	}
}

func TestModelRecordsAndQualifiedEndpoints(t *testing.T) {
	needCorpus(t)
	recs, err := LoadModel(corpusRoot, "kube-prometheus-stack", "92.10.1")
	if err != nil {
		t.Fatal(err)
	}
	m := recs[0]
	if m.Type != Model || m.Key != "model:kube-prometheus-stack@92.10.1" ||
		!strings.Contains(m.Text, "ServiceMonitor") || !strings.Contains(m.Text, "20 relationships") {
		t.Fatalf("model record = %+v", m)
	}
	// kube-prometheus-stack relationships point at Kubernetes kinds; the endpoint keeps the selector's model.
	found := false
	for _, r := range recs {
		for _, ref := range append(append([]string{}, r.FromRefs...), r.ToRefs...) {
			if ref == "kubernetes/ServiceAccount" {
				found = true
			}
		}
	}
	if !found {
		t.Error("no relationship endpoint qualified as kubernetes/ServiceAccount")
	}
}
